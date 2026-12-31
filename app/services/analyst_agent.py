import json
from typing import Any

from google import genai
from google.genai import types

from app.agent.prompts import (
    SYSTEM_INSTRUCTION,
    build_comparison_prompt,
    build_health_audit_prompt,
    build_quality_prompt,
    build_statistics_prompt,
)
from app.agent.tools import build_tool_declarations, execute_tool
from app.core.config import Settings
from app.schemas.agent import (
    AnalysisResponse,
    AuditFinding,
    AuditRecommendation,
    ChatMessage,
    HealthAuditResponse,
    ToolCallTrace,
)
from app.services.data_cleaner_client import DataCleanerClient
from app.services.health_metrics import compute_health_metrics
from app.services.ml_analyzer import load_dataframe, run_ml_deep_analysis


class DataAnalystAgentError(Exception):
    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class DataAnalystAgent:
    """3-Tier Hybrid Data Analysis Agent (ML + Pandas + Google Gemini)."""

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
        contents: list[types.Content] = [
            types.Content(
                role="user" if item.role == "user" else "model",
                parts=[types.Part.from_text(text=item.content)],
            )
            for item in (history or [])
        ]

        context_hints = [f"Ngữ cảnh hiện tại: job_id = {job_id}."]
        if x_column_id is not None and y_column_id is not None:
            context_hints.append(
                f"Người dùng đang chọn cặp cột x_column_id = {x_column_id}, y_column_id = {y_column_id}."
            )
        user_prompt = "\n".join(context_hints) + f"\n\nCâu hỏi của người dùng:\n{message}"
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)]))

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=build_tool_declarations(),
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
                result = await execute_tool(
                    self.data_cleaner, call.name, call_args, job_id=job_id, token=token
                )
                tool_parts.append(
                    types.Part.from_function_response(name=call.name, response={"result": result})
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
        answer_text = (response.text or "").strip() or "Không nhận được nội dung phân tích từ mô hình AI."
        return AnalysisResponse(
            job_id=job_id,
            answer=answer_text,
            model=self.settings.gemini_model,
            tools_used=tools_used,
        )

    async def analyze_quality(
        self, job_id: int, token: str, suspicious_limit: int = 25, focus: str | None = None
    ) -> AnalysisResponse:
        data = await self.data_cleaner.get_quality_report(
            job_id=job_id, token=token, offset=0, limit=suspicious_limit
        )
        return await self._generate_direct_analysis(
            job_id=job_id,
            prompt=build_quality_prompt(job_id, data, focus),
            tools_used=[ToolCallTrace(tool="get_quality_report", arguments={"limit": suspicious_limit})],
        )

    async def analyze_statistics(
        self, job_id: int, token: str, focus: str | None = None
    ) -> AnalysisResponse:
        data = await self.data_cleaner.get_column_statistics(job_id=job_id, token=token)
        return await self._generate_direct_analysis(
            job_id=job_id,
            prompt=build_statistics_prompt(job_id, data, focus),
            tools_used=[ToolCallTrace(tool="get_column_statistics", arguments={})],
        )

    async def analyze_comparison(
        self, job_id: int, x_column_id: int, y_column_id: int, token: str, focus: str | None = None
    ) -> AnalysisResponse:
        data = await self.data_cleaner.get_column_comparison(
            job_id=job_id, x_column_id=x_column_id, y_column_id=y_column_id, token=token
        )
        return await self._generate_direct_analysis(
            job_id=job_id,
            prompt=build_comparison_prompt(job_id, x_column_id, y_column_id, data, focus),
            tools_used=[
                ToolCallTrace(
                    tool="compare_two_columns",
                    arguments={"x_column_id": x_column_id, "y_column_id": y_column_id},
                )
            ],
        )

    async def health_audit(
        self, job_id: int, token: str, suspicious_limit: int = 25
    ) -> HealthAuditResponse:
        job_data = await self.data_cleaner.get_processing_job(job_id=job_id, token=token)
        quality_data = await self.data_cleaner.get_quality_report(
            job_id=job_id, token=token, offset=0, limit=suspicious_limit
        )
        stats_data = await self.data_cleaner.get_column_statistics(job_id=job_id, token=token)
        metrics = compute_health_metrics(job_data, quality_data, stats_data)

        await self._enrich_with_ml_signals(metrics, job_id=job_id, token=token)

        findings = [AuditFinding(**s) for s in metrics["signals"]]
        summary = (
            f"Điểm sức khỏe dữ liệu đạt {metrics['health_score']}/100 ({metrics['health_grade']}). "
            f"Phát hiện {len(findings)} điểm cần lưu ý trên {metrics['total_columns']} cột."
        )
        summary, recommendations = await self._synthesize_audit_with_llm(metrics, summary, findings)

        snapshot = {k: v for k, v in metrics.items() if k != "signals"}
        return HealthAuditResponse(
            job_id=job_id,
            health_score=metrics["health_score"],
            health_grade=metrics["health_grade"],
            summary=summary,
            findings=findings,
            recommendations=recommendations,
            metrics_snapshot=snapshot,
            model=self.settings.gemini_model,
        )

    async def _enrich_with_ml_signals(self, metrics: dict[str, Any], job_id: int, token: str) -> None:
        if not hasattr(self.data_cleaner, "download_cleaned_file"):
            return
        try:
            content, filename = await self.data_cleaner.download_cleaned_file(job_id=job_id, token=token)
            ml_summary = run_ml_deep_analysis(load_dataframe(content, filename))
        except Exception:
            return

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
                    "detail": f"Hai cột {corr['column_a']} và {corr['column_b']} có hệ số tương quan r = {corr['correlation']}.",
                    "metric": f"r = {corr['correlation']}",
                }
            )

    async def _synthesize_audit_with_llm(
        self,
        metrics: dict[str, Any],
        default_summary: str,
        findings: list[AuditFinding],
    ) -> tuple[str, list[AuditRecommendation]]:
        summary = default_summary
        recommendations: list[AuditRecommendation] = []
        try:
            client = self._get_genai_client()
            response = await client.aio.models.generate_content(
                model=self.settings.gemini_model,
                contents=build_health_audit_prompt(metrics),
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            parsed = json.loads((response.text or "").strip())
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
            pass

        if not recommendations and findings:
            recommendations.append(
                AuditRecommendation(
                    priority="medium",
                    title="Kiểm tra các cột có cảnh báo cao",
                    action_detail="Ưu tiên xử lý các cột có tỷ lệ lỗi cao hoặc biến động mạnh (CV >= 0.5) bằng quy tắc handle_outliers hoặc missing_values.",
                    suggested_rule="handle_outliers",
                )
            )
        return summary, recommendations
