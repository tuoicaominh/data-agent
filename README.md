# Mzith-Agent — AI Data Analyst cho Data Cleaner

Microservice FastAPI sử dụng **Google Gemini (`google-genai`)** để đọc, phân tích và giải thích dữ liệu từ hệ thống **Data Cleaner** (`DATA-CLEANING-AND-ANALYSIS-`).

## Tính năng

- **Chat hỏi đáp có gọi công cụ (Tool-Calling)** (`POST /api/agent/chat`): AI tự động gọi các API của Data Cleaner (`processing-jobs`, `quality`, `statistics`, `comparison`) bằng chính JWT Bearer token của người dùng để trả lời chính xác theo số liệu thực tế.
- **Phân tích Báo cáo chất lượng** (`POST /api/agent/analyze-quality`): Giải thích tổng hợp lỗi (`quality_issues`), các bản ghi đáng ngờ (`suspicious_records`) và gợi ý quy tắc làm sạch.
- **Phân tích Thống kê từng cột** (`POST /api/agent/analyze-statistics`): Nhận xét phân bố dữ liệu, giá trị nổi bật/ngoại lai và gợi ý cặp cột đáng so sánh.
- **Phân tích Biểu đồ 2 cột** (`POST /api/agent/analyze-comparison`): Giải thích mối quan hệ giữa hai cột `x_column_id` và `y_column_id` từ biểu đồ khám phá dữ liệu.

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

## Chạy kiểm thử

```powershell
pytest -v
```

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
