# Báo cáo Xây dựng và Nâng cấp Mzith-Agent (AI Data Analyst)

**Ngày cập nhật:** 31/12/2026  
**Phiên bản:** 0.2.0 (Kiến trúc Lai 3 tầng: ML + Pandas + Gemini)  
**Hệ thống tích hợp:** Data Cleaner (`DATA-CLEANING-AND-ANALYSIS-`)

---

## 1. Tổng quan mục tiêu

**Mzith-Agent** là microservice FastAPI chuyên phân tích và kiểm định dữ liệu cho hệ thống **Data Cleaner**. Thay vì chỉ dừng ở mức gọi LLM diễn giải văn bản, Mzith-Agent được phát triển qua 3 giai đoạn để trở thành một **Trợ lý Kiểm định & Phân tích Dữ liệu Lai 3 tầng**:
- Không bịa số liệu: mọi chỉ số định lượng đều được tính trực tiếp bằng Python (`pandas` + `scikit-learn`).
- Bảo mật theo phiên người dùng: chuyển tiếp trực tiếp **Bearer JWT** của người dùng sang Data Cleaner API.
- Trả về kết quả vừa có **Chat hỏi đáp tự nhiên**, vừa có **JSON có cấu trúc** để Frontend hiển thị trực quan (Điểm sức khỏe, Thẻ cảnh báo bất ổn/biến động, Biện pháp cải thiện).

---

## 2. Lịch sử các giai đoạn thay đổi

### Giai đoạn 1 — Khởi tạo Microservice & Kết nối Data Cleaner (`8bba914`)
- Khởi tạo cấu trúc FastAPI độc lập chạy ở cổng `8001` (`app/main.py`, `app/core/config.py`, `Dockerfile`, `.env.example`, `requirements.txt`).
- Xây dựng `app/services/data_cleaner_client.py` (`httpx` async) gọi 4 endpoint của Data Cleaner bằng JWT người dùng:
  - `GET /api/processing-jobs/{job_id}`
  - `GET /api/analysis/cleaned-files/{job_id}/quality`
  - `GET /api/analysis/cleaned-files/{job_id}/statistics`
  - `GET /api/analysis/cleaned-files/{job_id}/comparison`
- Xây dựng `app/services/analyst_agent.py` dùng **Google Gemini (`google-genai`, mặc định `gemini-2.5-flash`)** với cơ chế **Function Calling (Tool-Calling)** và 4 API:
  - `POST /api/agent/chat`
  - `POST /api/agent/analyze-quality`
  - `POST /api/agent/analyze-statistics`
  - `POST /api/agent/analyze-comparison`
- Tạo bộ kiểm thử `tests/test_agent_api.py` (mock Data Cleaner & Gemini client).

### Giai đoạn 2 — Bộ máy Kiểm định Sức khỏe Dữ liệu & Cảnh báo Biến động (`8bba914`)
- Tạo `app/services/health_metrics.py` tính toán định lượng bằng Python:
  - **Điểm sức khỏe dữ liệu (`health_score`: 0–100)** và xếp loại (`Tốt`, `Khá`, `Trung bình`, `Cần cải thiện`).
  - **Phát hiện biến động mạnh (Volatility)** theo hệ số biến thiên ($CV = \text{std} / |\text{mean}|$, cảnh báo khi $CV \ge 0.5$, nghiêm trọng khi $CV \ge 1.0$).
  - **Phát hiện bất ổn tồn đọng**: giá trị thiếu còn lại sau khi làm sạch và tỷ lệ lỗi tệp nguồn.
- Thêm endpoint `POST /api/agent/health-audit` trả về JSON có cấu trúc (`HealthAuditResponse`) gồm `health_score`, `health_grade`, `summary`, `findings` (mức `high/medium/low`) và `recommendations` (kèm `suggested_rule`).

### Giai đoạn 3 — Nâng cấp Kiến trúc Lai 3 tầng: ML + Pandas + Gemini (`e7dcdfb`)
- Bổ sung thư viện `pandas`, `scikit-learn`, `openpyxl` vào `requirements.txt`.
- Mở rộng `data_cleaner_client.py` thêm hàm `download_cleaned_file(job_id, token)` tải trực tiếp tệp kết quả từ `/api/processing-jobs/{job_id}/output`.
- Tạo **Tầng ML & Pandas Engine** (`app/services/ml_analyzer.py`):
  - **IsolationForest (`scikit-learn`)**: Phát hiện các dòng bất thường đa biến trực tiếp trên tệp đã làm sạch (kèm điểm bất thường và mẫu dòng).
  - **Ma trận tương quan Pearson**: Tự động trích xuất các cặp cột có tương quan mạnh ($|r| \ge 0.6$).
  - **Độ lệch phân bố (Skewness)**: Phát hiện các cột lệch phân bố mạnh ($|\text{skew}| \ge 1.0$).
  - **Pandas Query Engine (`query_dataframe`)**: Cho phép lọc, gom nhóm (`group_by`), tính `count/sum/mean/min/max/median` và lấy Top-N an toàn.
- Gắn thêm 2 công cụ Function Calling mới (`run_ml_deep_analysis`, `query_cleaned_dataset`) vào `analyst_agent.py` và tự động tích hợp kết quả ML vào `POST /api/agent/health-audit`.

### Giai đoạn 4 — Refactor & Chuẩn hóa kiến trúc (`0516f4a`)
- Tách riêng gói `app/agent/` gồm `prompts.py` (`SYSTEM_INSTRUCTION` & prompt builders) và `tools.py` (khai báo Gemini Function Calling & bộ điều phối `execute_tool`).
- Thu gọn `app/services/analyst_agent.py` chỉ còn vai trò điều phối (`_enrich_with_ml_signals`, `_synthesize_audit_with_llm`).
- Loại bỏ lặp code `try/except` ở 5 route trong `app/api/routes/agent.py` bằng helper dùng chung `_run_agent_call`.

---

## 3. Kiểm thử & Xác minh
- Toàn bộ mã nguồn Python đã được kiểm tra cú pháp (`py_compile`) không có lỗi.
- Đã kiểm thử thực thi hàm `compute_health_metrics` và chuẩn bị đầy đủ unit tests trong `tests/test_agent_api.py`.
- Toàn bộ dự án đã được quản lý bằng Git trên nhánh `main`, cấu hình sẵn remote `https://github.com/tuoicaominh/data-agent.git`.
