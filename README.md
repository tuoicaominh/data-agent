# Mzith-Agent — AI Data Analyst cho Data Cleaner

Microservice FastAPI sử dụng **Google Gemini (`google-genai`)** để đọc, phân tích và giải thích dữ liệu từ hệ thống **Data Cleaner** (`DATA-CLEANING-AND-ANALYSIS-`).

## Tính năng (Kiến trúc Lai 3 tầng: ML + Pandas + Gemini)

- **Tầng 1 — Machine Learning (`scikit-learn` IsolationForest + Correlation + Skewness)**: Tải trực tiếp tệp đã làm sạch từ Data Cleaner để phát hiện dòng bất thường đa biến, ma trận tương quan mạnh ($|r| \ge 0.6$) và độ lệch phân bố.
- **Tầng 2 — Pandas Query Engine**: Truy vấn trực tiếp trên bảng dữ liệu đã làm sạch (lọc, `group_by`, `sum/mean/count/min/max/median`, Top-N).
- **Tầng 3 — Google Gemini (`google-genai`)**:
  - **Đánh giá sức khỏe dữ liệu có cấu trúc** (`POST /api/agent/health-audit`): Trả về Điểm sức khỏe (0–100), thẻ cảnh báo bất ổn/biến động và đề xuất cải thiện.
  - **Chat hỏi đáp có gọi công cụ (Tool-Calling)** (`POST /api/agent/chat`): Tự động gọi API Data Cleaner, chạy ML IsolationForest hoặc truy vấn Pandas để trả lời theo số liệu thật.
  - **Phân tích nhanh**: `POST /api/agent/analyze-quality`, `POST /api/agent/analyze-statistics`, `POST /api/agent/analyze-comparison`.

## Cài đặt & Chạy (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Mở `.env` và điền `GEMINI_API_KEY` của bạn, sau đó chạy server ở cổng `8001` (để không trùng cổng `8000` của Data Cleaner):

```powershell
uvicorn app.main:app --reload --port 8001
```

- Swagger UI: `http://127.0.0.1:8001/docs`
- Health check: `http://127.0.0.1:8001/api/health`

### Chạy nhanh bằng Docker Compose

```powershell
Copy-Item .env.example .env
# Điền GEMINI_API_KEY vào .env
docker compose up --build -d
```

## Kiểm thử & CI

```powershell
pytest -v
```

Repo đã tích hợp sẵn **GitHub Actions CI** (`.github/workflows/ci.yml`) tự động chạy `pytest` trên mỗi lần push/PR vào nhánh `main`. Báo cáo chi tiết các giai đoạn phát triển nằm trong thư mục `docs/reports/`.

## Tích hợp với Frontend Data Cleaner

Frontend chỉ cần gửi JWT đang lưu của người dùng trong header `Authorization: Bearer <token>`:

```javascript
const res = await fetch("http://127.0.0.1:8001/api/agent/chat", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "Authorization": `Bearer ${accessToken}`,
  },
  body: JSON.stringify({
    job_id: selectedJobId,
    message: "Giải thích các lỗi chất lượng nghiêm trọng nhất trong tệp này",
  }),
});
const data = await res.json();
console.log(data.answer);
```
