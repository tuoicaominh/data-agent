from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import Settings, get_settings
from app.schemas.agent import (
    AnalysisResponse,
    ChatRequest,
    ComparisonAnalysisRequest,
    HealthAuditRequest,
    HealthAuditResponse,
    QualityAnalysisRequest,
    StatisticsAnalysisRequest,
)
from app.services.analyst_agent import DataAnalystAgent, DataAnalystAgentError
from app.services.data_cleaner_client import DataCleanerAPIError, DataCleanerClient

router = APIRouter(prefix="/agent", tags=["AI Data Analyst"])
bearer_scheme = HTTPBearer(auto_error=False)


def require_bearer_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise HTTPException(
            status_code=401,
            detail="Thiếu Authorization Bearer token từ phiên đăng nhập Data Cleaner.",
        )
    return credentials.credentials


def get_analyst_agent(settings: Settings = Depends(get_settings)) -> DataAnalystAgent:
    client = DataCleanerClient(
        base_url=settings.data_cleaner_api_url,
        timeout_seconds=settings.data_cleaner_timeout_seconds,
    )
    return DataAnalystAgent(settings=settings, data_cleaner_client=client)


@router.post("/chat", response_model=AnalysisResponse)
async def chat_with_analyst(
    payload: ChatRequest,
    token: str = Depends(require_bearer_token),
    agent: DataAnalystAgent = Depends(get_analyst_agent),
):
    try:
        return await agent.chat(
            job_id=payload.job_id,
            message=payload.message,
            token=token,
            history=payload.history,
            x_column_id=payload.x_column_id,
            y_column_id=payload.y_column_id,
        )
    except DataCleanerAPIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except DataAnalystAgentError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/analyze-quality", response_model=AnalysisResponse)
async def analyze_quality_report(
    payload: QualityAnalysisRequest,
    token: str = Depends(require_bearer_token),
    agent: DataAnalystAgent = Depends(get_analyst_agent),
):
    try:
        return await agent.analyze_quality(
            job_id=payload.job_id,
            token=token,
            suspicious_limit=payload.suspicious_limit,
            focus=payload.focus,
        )
    except DataCleanerAPIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except DataAnalystAgentError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/analyze-statistics", response_model=AnalysisResponse)
async def analyze_column_statistics(
    payload: StatisticsAnalysisRequest,
    token: str = Depends(require_bearer_token),
    agent: DataAnalystAgent = Depends(get_analyst_agent),
):
    try:
        return await agent.analyze_statistics(
            job_id=payload.job_id,
            token=token,
            focus=payload.focus,
        )
    except DataCleanerAPIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except DataAnalystAgentError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/analyze-comparison", response_model=AnalysisResponse)
async def analyze_column_comparison(
    payload: ComparisonAnalysisRequest,
    token: str = Depends(require_bearer_token),
    agent: DataAnalystAgent = Depends(get_analyst_agent),
):
    if payload.x_column_id == payload.y_column_id:
        raise HTTPException(status_code=422, detail="Hãy chọn hai cột khác nhau để so sánh.")
    try:
        return await agent.analyze_comparison(
            job_id=payload.job_id,
            x_column_id=payload.x_column_id,
            y_column_id=payload.y_column_id,
            token=token,
            focus=payload.focus,
        )
    except DataCleanerAPIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except DataAnalystAgentError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/health-audit", response_model=HealthAuditResponse)
async def run_health_audit(
    payload: HealthAuditRequest,
    token: str = Depends(require_bearer_token),
    agent: DataAnalystAgent = Depends(get_analyst_agent),
):
    try:
        return await agent.health_audit(
            job_id=payload.job_id,
            token=token,
            suspicious_limit=payload.suspicious_limit,
        )
    except DataCleanerAPIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except DataAnalystAgentError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
