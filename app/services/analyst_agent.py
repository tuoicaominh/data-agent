import json
from typing import Any

from google import genai
from google.genai import types

from app.core.config import Settings
from app.schemas.agent import (
    AnalysisResponse,
    AuditFinding,
    AuditRecommendation,
    ChatMessage,
    HealthAuditResponse,
    ToolCallTrace,
)
from app.services.data_cleaner_client import DataCleanerAPIError, DataCleanerClient
from app.services.health_metrics import compute_health_metrics
from app.services.ml_analyzer import load_dataframe, query_dataframe, run_ml_deep_analysis

SYSTEM_INSTRUCTION = """Bạn là **Mzith Data Analyst**, trợ lý AI chuyên sâu về phân tích dữ liệu cho hệ thống **Data Cleaner**.

Nhiệm vụ của bạn:
1. Đọc và giải thích **Báo cáo chất lượng dữ liệu** (`quality_issues` và `suspicious_records` của tệp nguồn trước khi làm sạch).
2. Đọc và giải thích **Thống kê từng cột** (`statistics`, `chart_type`, `chart_data` của tệp đã làm sạch).
3. Đọc và giải thích **Biểu đồ khám phá hai cột** (`comparison` giữa cột X và cột Y của tệp đã làm sạch).
4. Trả lời các câu hỏi phân tích bằng tiếng Việt rõ ràng, súc tích, có cấu trúc (dùng gạch đầu dòng hoặc bảng khi cần), luôn bám sát số liệu thực tế từ hệ thống.

Nguyên tắc bắt buộc:
- **Không bao giờ bịa số liệu.** Mọi con số, tên cột, tỷ lệ, hoặc giá trị bất thường phải lấy trực tiếp từ dữ liệu công cụ trả về.
- Khi thiếu dữ liệu để trả lời, hãy gọi công cụ tương ứng (`get_processing_job`, `get_quality_report`, `get_column_statistics`, `compare_two_columns`).
- Nếu người dùng hỏi về mối quan hệ giữa hai cột theo tên cột, hãy gọi `get_column_statistics` trước để tra cứu `column_id`, sau đó gọi `compare_two_columns`.
- Giải thích dễ hiểu cho cả người không chuyên kỹ thuật, đồng thời nêu rõ ý nghĩa thực tiễn và gợi ý bước kiểm tra/làm sạch tiếp theo nếu phát hiện bất thường.
"""


def _build_tool_declarations() -> list[types.Tool]:
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="get_processing_job",
                    description="Lấy thông tin tổng quan về job làm sạch dữ liệu (trạng thái, quy tắc đã áp dụng, tệp đầu ra).",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={},
                    ),
                ),
                types.FunctionDeclaration(
                    name="get_quality_report",
                    description="Lấy báo cáo chất lượng dữ liệu của tệp nguồn trước khi làm sạch, gồm tổng hợp lỗi (quality_issues) và danh sách bản ghi đáng ngờ (suspicious_records).",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "offset": types.Schema(
                                type=types.Type.INTEGER,
                                description="Vị trí bắt đầu phân trang bản ghi đáng ngờ (mặc định 0).",
                            ),
                            "limit": types.Schema(
                                type=types.Type.INTEGER,
                                description="Số bản ghi đáng ngờ tối đa trả về (1 đến 100, mặc định 25).",
                            ),
                        },
                    ),
                ),
                types.FunctionDeclaration(
                    name="get_column_statistics",
                    description="Lấy danh sách cột (kèm column_id, column_name) và thống kê chi tiết từng cột của tệp đã làm sạch.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={},
                    ),
                ),
                types.FunctionDeclaration(
                    name="compare_two_columns",
                    description="Lấy dữ liệu biểu đồ so sánh hai cột X và Y của tệp đã làm sạch. Cần biết x_column_id và y_column_id khác nhau.",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "x_column_id": types.Schema(
                                type=types.Type.INTEGER,
                                description="ID của cột X (lấy từ get_column_statistics).",
                            ),
                            "y_column_id": types.Schema(
                                type=types.Type.INTEGER,
                                description="ID của cột Y (lấy từ get_column_statistics, phải khác x_column_id).",
                            ),
                        },
                        required=["x_column_id", "y_column_id"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="run_ml_deep_analysis",
                    description="Tải tệp đã làm sạch và chạy mô hình Machine Learning (IsolationForest) để phát hiện dòng bất thường đa biến, ma trận tương quan mạnh (|r| >= 0.6) và độ lệch phân bố (skewness).",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "contamination": types.Schema(
                                type=types.Type.NUMBER,
                                description="Tỷ lệ bất thường kỳ vọng cho IsolationForest (0.01 đến 0.2, mặc định 0.05).",
                            ),
                        },
                    ),
                ),
                types.FunctionDeclaration(
                    name="query_cleaned_dataset",
                    description="Truy vấn trực tiếp trên bảng dữ liệu đã làm sạch bằng Pandas (lọc theo điều kiện, gom nhóm group_by, tính sum/mean/count/min/max/median, lấy Top-N).",
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "group_by": types.Schema(type=types.Type.STRING, description="Tên cột để gom nhóm (tùy chọn)."),
                            "metric_column": types.Schema(type=types.Type.STRING, description="Tên cột cần tính toán (tùy chọn)."),
                            "agg": types.Schema(type=types.Type.STRING, description="Hàm tổng hợp: count, sum, mean, min, max, median."),
                            "filter_column": types.Schema(type=types.Type.STRING, description="Tên cột cần lọc (tùy chọn)."),
                            "filter_value": types.Schema(type=types.Type.STRING, description="Giá trị lọc khớp với filter_column (tùy chọn)."),
                            "sort_desc": types.Schema(type=types.Type.BOOLEAN, description="Sắp xếp giảm dần (mặc định true)."),
                            "limit": types.Schema(type=types.Type.INTEGER, description="Số kết quả tối đa (1–50, mặc định 10)."),
                        },
                    ),
                ),
            ]
        )
    ]


class DataAnalystAgentError(Exception):
    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class DataAnalystAgent:
    """Gemini-powered Data Analysis Agent integrated with Data Cleaner API."""

    def __init__(
        self,
        settings: Settings,
        data_cleaner_client: DataCleanerClient,
        genai_client: genai.Client | None = None,
    ):
        self.settings = settings
        self.data_cleaner = data_cleaner_client
        self._genai_client = genai_client

    def _get_genai_client(self) -> genai.Client:
        if self._genai_client is not None:
            return self._genai_client
        if not self.settings.gemini_api_key:
            raise DataAnalystAgentError(
                500,
                "Thiếu GEMINI_API_KEY. Hãy cấu hình biến môi trường GEMINI_API_KEY trong tệp .env.",
            )
        self._genai_client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._genai_client

    async def _execute_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        job_id: int,
        token: str,
    ) -> dict[str, Any]:
        try:
            if tool_name == "get_processing_job":
                return await self.data_cleaner.get_processing_job(job_id=job_id, token=token)
            if tool_name == "get_quality_report":
                offset = max(0, int(args.get("offset", 0)))
                limit = max(1, min(100, int(args.get("limit", 25))))
                return await self.data_cleaner.get_quality_report(
                    job_id=job_id, token=token, offset=offset, limit=limit
                )
            if tool_name == "get_column_statistics":
                return await self.data_cleaner.get_column_statistics(job_id=job_id, token=token)
            if tool_name == "compare_two_columns":
                x_id = int(args["x_column_id"])
                y_id = int(args["y_column_id"])
                return await self.data_cleaner.get_column_comparison(
                    job_id=job_id, x_column_id=x_id, y_column_id=y_id, token=token
                )
            if tool_name == "run_ml_deep_analysis":
                content, filename = await self.data_cleaner.download_cleaned_file(job_id=job_id, token=token)
                df = load_dataframe(content, filename)
                contamination = float(args.get("contamination", 0.05))
                return run_ml_deep_analysis(df, contamination=contamination)
            if tool_name == "query_cleaned_dataset":
                content, filename = await self.data_cleaner.download_cleaned_file(job_id=job_id, token=token)
                df = load_dataframe(content, filename)
                return query_dataframe(
                    df,
                    group_by=args.get("group_by"),
                    metric_column=args.get("metric_column"),
                    agg=str(args.get("agg", "count")),
                    filter_column=args.get("filter_column"),
                    filter_value=args.get("filter_value"),
                    sort_desc=bool(args.get("sort_desc", True)),
                    limit=int(args.get("limit", 10)),
                )
            return {"error": f"Công cụ không được hỗ trợ: {tool_name}"}
        except DataCleanerAPIError as exc:
            return {"error": exc.detail, "status_code": exc.status_code}
        except (KeyError, TypeError, ValueError) as exc:
            return {"error": f"Tham số công cụ không hợp lệ: {exc}"}

    async def chat(
        self,
        job_id: int,
        message: str,
        token: str,
        history: list[ChatMessage] | None = None,
        x_column_id: int | None = None,
        y_column_id: int | None = None,
    ) -> AnalysisResponse:
        client = self._get_genai_client()
        contents: list[types.Content] = []

        for item in history or []:
            role = "user" if item.role == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=item.content)]))

        context_hints = [f"Ngữ cảnh hiện tại: job_id = {job_id}."]
        if x_column_id is not None and y_column_id is not None:
            context_hints.append(
                f"Người dùng đang chọn cặp cột x_column_id = {x_column_id}, y_column_id = {y_column_id}."
            )
        user_prompt = "\n".join(context_hints) + f"\n\nCâu hỏi của người dùng:\n{message}"
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)]))

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=_build_tool_declarations(),
            temperature=0.2,
        )

        tools_used: list[ToolCallTrace] = []
        response = None

        for _ in range(self.settings.max_tool_turns):
            response = await client.aio.models.generate_content(
                model=self.settings.gemini_model,
                contents=contents,
                config=config,
            )
            function_calls = response.function_calls or []
            if not function_calls:
                break

            if response.candidates and response.candidates[0].content:
                contents.append(response.candidates[0].content)

            tool_parts: list[types.Part] = []
            for call in function_calls:
                call_args = dict(call.args) if call.args else {}
                tools_used.append(ToolCallTrace(tool=call.name, arguments=call_args))
                result = await self._execute_tool(call.name, call_args, job_id=job_id, token=token)
                tool_parts.append(
                    types.Part.from_function_response(
                        name=call.name,
                        response={"result": result},
                    )
                )
            contents.append(types.Content(role="user", parts=tool_parts))

        answer_text = (response.text or "").strip() if response is not None else ""
        if not answer_text:
            answer_text = "Xin lỗi, tôi chưa thể tổng hợp câu trả lời từ dữ liệu hiện có. Bạn hãy thử hỏi cụ thể hơn."

        return AnalysisResponse(
            job_id=job_id,
            answer=answer_text,
            model=self.settings.gemini_model,
            tools_used=tools_used,
        )

    async def _generate_direct_analysis(
        self,
        job_id: int,
        prompt: str,
        tools_used: list[ToolCallTrace],
    ) -> AnalysisResponse:
        client = self._get_genai_client()
        response = await client.aio.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.2,
            ),
        )
        answer_text = (response.text or "").strip()
        if not answer_text:
            answer_text = "Không nhận được nội dung phân tích từ mô hình AI."
        return AnalysisResponse(
            job_id=job_id,
            answer=answer_text,
            model=self.settings.gemini_model,
            tools_used=tools_used,
        )

    async def analyze_quality(
        self,
        job_id: int,
        token: str,
        suspicious_limit: int = 25,
        focus: str | None = None,
    ) -> AnalysisResponse:
        data = await self.data_cleaner.get_quality_report(
            job_id=job_id, token=token, offset=0, limit=suspicious_limit
        )
        prompt = (
            f"Hãy phân tích và giải thích chi tiết **Báo cáo chất lượng dữ liệu** cho `job_id = {job_id}`.\n"
            "Cấu trúc trả lời gồm:\n"
            "1. Tổng quan chất lượng tệp nguồn (mức độ nghiêm trọng của các lỗi).\n"
            "2. Phân tích từng nhóm vấn đề chính trong `quality_issues` (số lượng, tỷ lệ, cột bị ảnh hưởng).\n"
            "3. Nhận xét các ví dụ tiêu biểu trong `suspicious_records`.\n"
            "4. Đề xuất hành động kiểm tra hoặc tinh chỉnh quy tắc làm sạch.\n"
        )
        if focus:
            prompt += f"\nYêu cầu trọng tâm thêm từ người dùng: {focus}\n"
        prompt += f"\nDữ liệu JSON từ Data Cleaner:\n```json\n{json.dumps(data, ensure_ascii=False)}\n```"
        return await self._generate_direct_analysis(
            job_id=job_id,
            prompt=prompt,
            tools_used=[ToolCallTrace(tool="get_quality_report", arguments={"limit": suspicious_limit})],
        )

    async def analyze_statistics(
        self,
        job_id: int,
        token: str,
        focus: str | None = None,
    ) -> AnalysisResponse:
        data = await self.data_cleaner.get_column_statistics(job_id=job_id, token=token)
        prompt = (
            f"Hãy phân tích và giải thích **Thống kê từng cột** của tệp đã làm sạch cho `job_id = {job_id}`.\n"
            "Cấu trúc trả lời gồm:\n"
            "1. Tổng quan cấu trúc dữ liệu (số cột, nhóm kiểu dữ liệu).\n"
            "2. Điểm nổi bật của các cột quan trọng (phân bố, giá trị phổ biến, giá trị cực trị/ngoại lai, tỷ lệ thiếu còn lại nếu có).\n"
            "3. Gợi ý 2-3 cặp cột đáng khám phá ở mục so sánh hai cột.\n"
        )
        if focus:
            prompt += f"\nYêu cầu trọng tâm thêm từ người dùng: {focus}\n"
        prompt += f"\nDữ liệu JSON từ Data Cleaner:\n```json\n{json.dumps(data, ensure_ascii=False)}\n```"
        return await self._generate_direct_analysis(
            job_id=job_id,
            prompt=prompt,
            tools_used=[ToolCallTrace(tool="get_column_statistics", arguments={})],
        )

    async def analyze_comparison(
        self,
        job_id: int,
        x_column_id: int,
        y_column_id: int,
        token: str,
        focus: str | None = None,
    ) -> AnalysisResponse:
        data = await self.data_cleaner.get_column_comparison(
            job_id=job_id, x_column_id=x_column_id, y_column_id=y_column_id, token=token
        )
        prompt = (
            f"Hãy phân tích và giải thích **Biểu đồ so sánh hai cột** (`x_column_id={x_column_id}`, `y_column_id={y_column_id}`) cho `job_id = {job_id}`.\n"
            "Cấu trúc trả lời gồm:\n"
            "1. Ý nghĩa của loại biểu đồ đang dùng và mối quan hệ giữa hai cột.\n"
            "2. Các xu hướng, nhóm nổi bật, giá trị cao nhất/thấp nhất hoặc điểm bất thường.\n"
            "3. Kết luận ngắn gọn và lưu ý khi diễn giải biểu đồ.\n"
        )
        if focus:
            prompt += f"\nYêu cầu trọng tâm thêm từ người dùng: {focus}\n"
        prompt += f"\nDữ liệu JSON từ Data Cleaner:\n```json\n{json.dumps(data, ensure_ascii=False)}\n```"
        return await self._generate_direct_analysis(
            job_id=job_id,
            prompt=prompt,
            tools_used=[
                ToolCallTrace(
                    tool="compare_two_columns",
                    arguments={"x_column_id": x_column_id, "y_column_id": y_column_id},
                )
            ],
        )

    async def health_audit(
        self,
        job_id: int,
        token: str,
        suspicious_limit: int = 25,
    ) -> HealthAuditResponse:
        job_data = await self.data_cleaner.get_processing_job(job_id=job_id, token=token)
        quality_data = await self.data_cleaner.get_quality_report(
            job_id=job_id, token=token, offset=0, limit=suspicious_limit
        )
        stats_data = await self.data_cleaner.get_column_statistics(job_id=job_id, token=token)

        metrics = compute_health_metrics(job_data, quality_data, stats_data)

        # Tier 1 ML enrichment: run IsolationForest & correlation on the actual cleaned file when available
        ml_summary: dict[str, Any] | None = None
        if hasattr(self.data_cleaner, "download_cleaned_file"):
            try:
                content, filename = await self.data_cleaner.download_cleaned_file(job_id=job_id, token=token)
                df = load_dataframe(content, filename)
                ml_summary = run_ml_deep_analysis(df)
                ml_anom = ml_summary.get("ml_anomalies") or {}
                if ml_anom.get("enabled") and ml_anom.get("anomaly_count", 0) > 0:
                    metrics["signals"].insert(
                        0,
                        {
                            "severity": "high" if ml_anom["anomaly_rate"] >= 0.05 else "medium",
                            "category": "ml_anomaly",
                            "column": ", ".join(ml_summary.get("numeric_columns", [])[:4]) or "Đa biến",
                            "title": "Phát hiện bất thường đa biến (IsolationForest)",
                            "detail": (
                                f"Mô hình ML IsolationForest phát hiện {ml_anom['anomaly_count']} dòng bất thường "
                                f"({ml_anom['anomaly_rate'] * 100:.1f}% tổng số dòng)."
                            ),
                            "metric": f"{ml_anom['anomaly_count']} dòng ({ml_anom['anomaly_rate'] * 100:.1f}%)",
                        },
                    )
                for corr in (ml_summary.get("strong_correlations") or [])[:2]:
                    metrics["signals"].append(
                        {
                            "severity": "low",
                            "category": "correlation",
                            "column": f"{corr['column_a']} ↔ {corr['column_b']}",
                            "title": f"Tương quan mạnh ({corr['direction']})",
                            "detail": (
                                f"Hai cột {corr['column_a']} và {corr['column_b']} có hệ số tương quan r = {corr['correlation']}."
                            ),
                            "metric": f"r = {corr['correlation']}",
                        }
                    )
            except Exception:
                ml_summary = None

        deterministic_findings = [
            AuditFinding(
                severity=s["severity"],
                category=s["category"],
                column=s["column"],
                title=s["title"],
                detail=s["detail"],
                metric=s.get("metric"),
            )
            for s in metrics["signals"]
        ]

        prompt = (
            "Bạn là chuyên gia kiểm định dữ liệu. Dựa trên các chỉ số định lượng ĐÃ TÍNH SẴN dưới đây "
            "(KHÔNG tự bịa số liệu mới), hãy trả về ĐÚNG 1 JSON object có cấu trúc:\n"
            "{\n"
            '  "summary": "Tóm tắt 2-3 câu về sức khỏe dữ liệu, mức độ biến động và điểm cần chú ý nhất.",\n'
            '  "recommendations": [\n'
            '    {"priority": "high|medium|low", "title": "Tiêu đề ngắn", "action_detail": "Biện pháp cụ thể", "suggested_rule": "handle_outliers|missing_values|standardize_text|normalize_format|remove_duplicates|null"}\n'
            "  ]\n"
            "}\n\n"
            f"Chỉ số định lượng đã tính:\n```json\n{json.dumps(metrics, ensure_ascii=False)}\n```"
        )

        summary = (
            f"Điểm sức khỏe dữ liệu đạt {metrics['health_score']}/100 ({metrics['health_grade']}). "
            f"Phát hiện {len(deterministic_findings)} điểm cần lưu ý trên {metrics['total_columns']} cột."
        )
        recommendations: list[AuditRecommendation] = []

        try:
            client = self._get_genai_client()
            response = await client.aio.models.generate_content(
                model=self.settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            raw_text = (response.text or "").strip()
            if raw_text:
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    if isinstance(parsed.get("summary"), str) and parsed["summary"].strip():
                        summary = parsed["summary"].strip()
                    for rec in parsed.get("recommendations") or []:
                        if isinstance(rec, dict) and rec.get("title") and rec.get("action_detail"):
                            prio = rec.get("priority", "medium")
                            if prio not in {"high", "medium", "low"}:
                                prio = "medium"
                            recommendations.append(
                                AuditRecommendation(
                                    priority=prio,
                                    title=str(rec["title"]),
                                    action_detail=str(rec["action_detail"]),
                                    suggested_rule=rec.get("suggested_rule"),
                                )
                            )
        except Exception:
            # Fallback to deterministic recommendations if LLM response cannot be parsed
            pass

        if not recommendations and deterministic_findings:
            recommendations.append(
                AuditRecommendation(
                    priority="medium",
                    title="Kiểm tra các cột có cảnh báo cao",
                    action_detail="Ưu tiên xử lý các cột có tỷ lệ lỗi cao hoặc biến động mạnh (CV >= 0.5) bằng quy tắc handle_outliers hoặc missing_values.",
                    suggested_rule="handle_outliers",
                )
            )

        snapshot = {k: v for k, v in metrics.items() if k != "signals"}
        return HealthAuditResponse(
            job_id=job_id,
            health_score=metrics["health_score"],
            health_grade=metrics["health_grade"],
            summary=summary,
            findings=deterministic_findings,
            recommendations=recommendations,
            metrics_snapshot=snapshot,
            model=self.settings.gemini_model,
        )
