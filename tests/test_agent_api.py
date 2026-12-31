from types import SimpleNamespace
from fastapi.testclient import TestClient

from app.api.routes.agent import get_analyst_agent
from app.core.config import Settings
from app.main import app
from app.services.analyst_agent import DataAnalystAgent


class FakeDataCleanerClient:
    async def get_processing_job(self, job_id: int, token: str):
        return {"id": job_id, "status": "COMPLETED", "actions": [{"type": "remove_duplicates"}]}

    async def get_quality_report(self, job_id: int, token: str, offset: int = 0, limit: int = 25):
        return {
            "quality_issues": [
                {
                    "id": 1,
                    "column_name": "Age",
                    "issue_type": "MISSING_VALUE",
                    "expected_type": None,
                    "issue_count": 12,
                    "issue_rate": 0.12,
                }
            ],
            "suspicious_records": [
                {
                    "id": 10,
                    "source_row_number": 5,
                    "column_name": "Age",
                    "original_value": "",
                    "issue_type": "MISSING_VALUE",
                    "expected_type": None,
                    "reason": "Giá trị bị thiếu",
                }
            ],
            "suspicious_total": 12,
        }

    async def get_column_statistics(self, job_id: int, token: str):
        return {
            "columns": [
                {
                    "column_id": 1,
                    "column_name": "Age",
                    "statistics": {"valid_count": 88, "missing_count": 0, "mean": 29.5},
                    "chart_type": "histogram",
                    "chart_data": [],
                },
                {
                    "column_id": 2,
                    "column_name": "Salary",
                    "statistics": {"valid_count": 88, "missing_count": 0, "mean": 1500.0},
                    "chart_type": "histogram",
                    "chart_data": [],
                },
            ]
        }

    async def get_column_comparison(self, job_id: int, x_column_id: int, y_column_id: int, token: str):
        return {
            "chart_type": "scatter",
            "x_name": "Age",
            "y_name": "Salary",
            "points": [{"x": 25, "y": 1200}, {"x": 35, "y": 2000}],
        }


class FakeAsyncModels:
    def __init__(self, responses):
        self._responses = list(responses)

    async def generate_content(self, **kwargs):
        return self._responses.pop(0)


class FakeGenAIClient:
    def __init__(self, responses):
        self.aio = SimpleNamespace(models=FakeAsyncModels(responses))


def _override_agent(responses):
    settings = Settings(gemini_api_key="test-key", gemini_model="gemini-2.5-flash")
    agent = DataAnalystAgent(
        settings=settings,
        data_cleaner_client=FakeDataCleanerClient(),
        genai_client=FakeGenAIClient(responses),
    )
    app.dependency_overrides[get_analyst_agent] = lambda: agent


def test_health_check():
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["service"] == "Mzith-Agent Data Analyst"


def test_chat_requires_bearer_token():
    client = TestClient(app)
    res = client.post("/api/agent/chat", json={"job_id": 1, "message": "Tóm tắt chất lượng dữ liệu"})
    assert res.status_code == 401


def test_chat_with_tool_calling():
    tool_call_response = SimpleNamespace(
        function_calls=[SimpleNamespace(name="get_quality_report", args={"limit": 10})],
        candidates=[SimpleNamespace(content=None)],
        text="",
    )
    final_response = SimpleNamespace(
        function_calls=[],
        candidates=[],
        text="Cột Age có 12 giá trị thiếu (12%).",
    )
    _override_agent([tool_call_response, final_response])
    try:
        client = TestClient(app)
        res = client.post(
            "/api/agent/chat",
            headers={"Authorization": "Bearer fake-jwt"},
            json={"job_id": 42, "message": "Chất lượng dữ liệu thế nào?"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["job_id"] == 42
        assert "Age" in body["answer"]
        assert body["tools_used"] == [{"tool": "get_quality_report", "arguments": {"limit": 10}}]
    finally:
        app.dependency_overrides.clear()


def test_analyze_quality_endpoint():
    _override_agent([SimpleNamespace(text="Báo cáo chất lượng: phát hiện 12 giá trị thiếu ở cột Age.")])
    try:
        client = TestClient(app)
        res = client.post(
            "/api/agent/analyze-quality",
            headers={"Authorization": "Bearer fake-jwt"},
            json={"job_id": 7, "suspicious_limit": 20},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["job_id"] == 7
        assert "12 giá trị thiếu" in body["answer"]
    finally:
        app.dependency_overrides.clear()


def test_analyze_comparison_rejects_same_column():
    _override_agent([SimpleNamespace(text="unused")])
    try:
        client = TestClient(app)
        res = client.post(
            "/api/agent/analyze-comparison",
            headers={"Authorization": "Bearer fake-jwt"},
            json={"job_id": 7, "x_column_id": 1, "y_column_id": 1},
        )
        assert res.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_health_audit_structured_response():
    _override_agent(
        [
            SimpleNamespace(
                text='{"summary":"Dữ liệu khá ổn, chỉ có lỗi thiếu ở cột Age.","recommendations":[{"priority":"medium","title":"Điền giá trị thiếu cột Age","action_detail":"Dùng trung vị cho cột Age.","suggested_rule":"missing_values"}]}'
            )
        ]
    )
    try:
        client = TestClient(app)
        res = client.post(
            "/api/agent/health-audit",
            headers={"Authorization": "Bearer fake-jwt"},
            json={"job_id": 7},
        )
        assert res.status_code == 200
        body = res.json()
        assert 0 <= body["health_score"] <= 100
        assert body["health_grade"] in {"Tốt", "Khá", "Trung bình", "Cần cải thiện"}
        assert len(body["findings"]) >= 1
        assert len(body["recommendations"]) == 1
        assert body["recommendations"][0]["suggested_rule"] == "missing_values"
    finally:
        app.dependency_overrides.clear()
