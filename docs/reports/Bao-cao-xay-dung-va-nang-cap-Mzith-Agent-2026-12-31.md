# Báo cáo Tổng hợp Toàn bộ Thay đổi về AI (Mzith-Agent / `mzith-local-ml-v1`)

**Ngày cập nhật:** 31/12/2026  
**Phiên bản AI:** `mzith-local-ml-v1` (Self-Contained Local ML + Vietnamese NLQ/NLG)  
**Áp dụng cho:** `Mzith-Agent` (`data-agent`) & `DATA-CLEANING-AND-ANALYSIS-`

---

## 1. Tổng quan tiến hóa của hệ thống AI

Hệ thống AI phân tích & kiểm định dữ liệu được phát triển qua **5 giai đoạn** liên tiếp, từ một microservice gọi API LLM bên ngoài trở thành một **con AI tự chủ 100% chạy nội bộ** (không cần API key, không phụ thuộc Internet, phản hồi < 0.3 giây, không bịa số liệu) và được đóng gói trực tiếp vào `docker-compose.yaml` của `DATA-CLEANING-AND-ANALYSIS-`.

---

## 2. Chi tiết từng giai đoạn thay đổi về AI

### Giai đoạn 1 — Khởi tạo Microservice & Kết nối an toàn qua JWT
- Xây dựng microservice FastAPI độc lập chạy ở cổng `8001` (`app/main.py`, `app/core/config.py`, `Dockerfile`).
- Xây dựng `app/services/data_cleaner_client.py` (`httpx` async) chuyển tiếp trực tiếp **Bearer JWT** của người dùng để đọc dữ liệu thật từ Data Cleaner:
  - `GET /api/processing-jobs/{job_id}`
  - `GET /api/analysis/cleaned-files/{job_id}/quality`
  - `GET /api/analysis/cleaned-files/{job_id}/statistics`
  - `GET /api/analysis/cleaned-files/{job_id}/comparison`
  - `GET /api/processing-jobs/{job_id}/output` (tải tệp đã làm sạch phục vụ ML).

### Giai đoạn 2 — Bộ máy Kiểm định Sức khỏe Dữ liệu & Cảnh báo Biến động
- Xây dựng `app/services/health_metrics.py` tính toán định lượng:
  - **Điểm sức khỏe dữ liệu (`health_score`: 0–100)** và xếp loại (`Tốt`, `Khá`, `Trung bình`, `Cần cải thiện`).
  - **Phát hiện biến động mạnh (Volatility)** bằng hệ số biến thiên ($CV = \text{std} / |\text{mean}|$, cảnh báo khi $CV \ge 0.5$, nghiêm trọng khi $CV \ge 1.0$).
  - **Phát hiện bất ổn tồn đọng**: giá trị thiếu còn lại sau làm sạch và tỷ lệ lỗi tệp nguồn.
- Cung cấp endpoint có cấu trúc `POST /api/agent/health-audit` trả về `health_score`, `summary`, danh sách `findings` (mức `high/medium/low`) và `recommendations` (kèm `suggested_rule`).

### Giai đoạn 3 — Nâng cấp Machine Learning (`IsolationForest`) & Pandas Query Engine
- Xây dựng `app/services/ml_analyzer.py` với `scikit-learn` + `pandas`:
  - **IsolationForest**: Phát hiện các **dòng bất thường đa biến** trực tiếp trên tệp CSV/XLSX/JSON đã làm sạch (kèm số dòng, điểm bất thường và mẫu giá trị).
  - **Ma trận tương quan Pearson**: Tự động phát hiện cặp cột có tương quan mạnh ($|r| \ge 0.6$).
  - **Độ lệch phân bố (Skewness)**: Phát hiện các cột lệch phân bố mạnh ($|\text{skew}| \ge 1.0$).
  - **Pandas Query Engine (`query_dataframe`)**: Hỗ trợ lọc, `group_by`, tổng hợp (`count`, `sum`, `mean`, `min`, `max`, `median`) và lấy Top-N.
- Cập nhật công thức trừ điểm ML vào `health_score` (trừ 12 điểm nếu tỷ lệ dòng bất thường $\ge 5\%$, trừ 6 điểm nếu $\ge 2\%$).

### Giai đoạn 4 — Chuyển sang AI Tự chủ 100% (`mzith-local-ml-v1`) & Nâng cấp Hiểu ý định tiếng Việt
- Xây dựng `app/services/local_ai_engine.py` thay thế hoàn toàn sự phụ thuộc vào Google Gemini API (loại bỏ triệt để lỗi `404` / `503 high demand` và không cần `GEMINI_API_KEY`).
- Hỗ trợ hiểu ý định tiếng Việt đa dạng:
  - Hỏi chi tiết theo **tên cột cụ thể** (kèm Top 5 giá trị phổ biến từ Pandas).
  - Hỏi về **chất lượng / giá trị thiếu / lỗi / trùng lặp**.
  - Hỏi về **biến động / ngoại lai / bất thường / lệch phân bố**.
  - Hỏi về **tương quan / so sánh cặp cột**.
  - Hỏi nối tiếp chuyên sâu (*"còn điều gì khác không"*, *"phân tích sâu hơn"*, *"chi tiết hơn"*) → tự động trình bày 4 nhóm phát hiện sâu (dòng bất thường cụ thể từ IsolationForest, tương quan mạnh, skewness, lỗi nguồn) mà không lặp lại tóm tắt cũ.

### Giai đoạn 5 — Giao diện Trực quan, Nút "Áp dụng ngay" & Đóng gói 1-Clone
- Tách AI thành mục chức năng riêng **Đánh giá dữ liệu** (`#ai-evaluation`, `AiEvaluationPage.jsx`) ở thanh menu bên trái.
- Nâng cấp `AiAnalystPanel.jsx` & `HealthAuditView.jsx`:
  - **Tự động chạy Đánh giá tổng thể** ngay khi mở trang hoặc đổi tệp.
  - **Render Markdown đẹp** (tiêu đề, in đậm, thẻ `code`, gạch đầu dòng) trong khung chat và dọn sạch ký tự `**` thô.
  - Gắn nút **"Áp dụng ngay"** (1-Click Action) trên mỗi thẻ đề xuất để chạy lại job làm sạch với `suggested_rule` và chuyển thẳng sang kết quả mới.
- Đóng gói sẵn thư mục `ai-agent/` vào `DATA-CLEANING-AND-ANALYSIS-/docker-compose.yaml` để bất kỳ ai chỉ cần clone 1 repo duy nhất và chạy `docker compose up --build -d` là chạy được đồng thời **PostgreSQL + Backend API + AI Agent (`8001`)**.

---

## 3. Kiểm thử & CI/CD
- Unit tests đầy đủ tại `tests/test_agent_api.py` và `tests/test_health_metrics_and_ml.py`.
- GitHub Actions CI (`.github/workflows/ci.yml`) tự động chạy `pytest` trên mỗi lần push vào `main`.
