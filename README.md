# StudyRAG 📚

Ứng dụng hỗ trợ học tập và hỏi đáp tài liệu PDF bằng **Retrieval-Augmented Generation (RAG)**. StudyRAG truy xuất các đoạn tài liệu liên quan, gửi ngữ cảnh đến Google Gemini và hiển thị câu trả lời tiếng Việt kèm nguồn và số trang PDF.

## Tính năng

- Tải lên và xử lý nhiều tệp PDF trong giao diện Streamlit.
- Trích xuất, làm sạch văn bản và chia đoạn theo hai chiến lược `fixed` hoặc `recursive`.
- Tìm kiếm kết hợp **BM25** và **FAISS**, hợp nhất thứ hạng bằng **Reciprocal Rank Fusion (RRF)**.
- Tùy chọn xếp hạng lại kết quả bằng Cross-Encoder.
- Sinh câu trả lời bằng Gemini, kiểm tra ID nguồn trích dẫn và xử lý trạng thái thiếu căn cứ.
- Xem nguồn được dẫn, ngữ cảnh gửi đến Gemini và các đoạn Top-K đã truy xuất.
- Lưu chỉ mục trên máy để tái sử dụng khi tài liệu và cấu hình không đổi.
- Có bộ kiểm thử và script đánh giá truy xuất theo trang PDF.

## Luồng xử lý

```text
PDF → Trích xuất & làm sạch → Chia đoạn → Embedding & lập chỉ mục
                                            ↓
Câu hỏi → BM25 + FAISS → RRF → Reranker (tùy chọn)
                                            ↓
                         Chọn ngữ cảnh → Gemini → Câu trả lời + nguồn
```

## Công nghệ

| Thành phần | Công nghệ / mô hình |
| --- | --- |
| Giao diện | Streamlit |
| Đọc PDF | PyMuPDF |
| Embedding đa ngôn ngữ | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| Tìm kiếm vector | FAISS, `IndexFlatIP` với embedding chuẩn hóa |
| Tìm kiếm từ khóa | `rank-bm25` |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Sinh câu trả lời | Google Gemini qua `google-genai` |
| Kiểm thử | pytest |

## Cài đặt và chạy

### 1. Chuẩn bị môi trường

Sử dụng Python 3.10 trở lên; khuyến nghị Python 3.11. Cần kết nối Internet để cài thư viện, tải mô hình ở lần sử dụng đầu và gọi Gemini. Bạn cần API key có quyền truy cập Gemini.

Clone repository của bạn và mở terminal tại thư mục gốc dự án.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu PowerShell không cho phép kích hoạt môi trường, có thể dùng trực tiếp `.\.venv\Scripts\python.exe` thay cho `python` trong các lệnh tiếp theo.

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Cấu hình Gemini

Tạo tệp `.env` tại thư mục gốc, ngang hàng với `app.py`:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-flash-latest
```

| Biến | Ý nghĩa |
| --- | --- |
| `GEMINI_API_KEY` | Bắt buộc để sinh câu trả lời bằng Gemini. |
| `GEMINI_MODEL` | Tùy chọn; mã nguồn mặc định dùng `gemini-flash-latest`. Có thể đổi sang model mà API key của bạn được phép truy cập. |

Bạn cũng có thể nhập tên model trong thanh bên của ứng dụng. Không đưa API key thật vào README, mã nguồn hoặc commit; `.env` đã có trong `.gitignore`.

### 3. Khởi động ứng dụng

Chạy từ thư mục gốc dự án:

```bash
python -m streamlit run app.py
```

Mở địa chỉ được Streamlit hiển thị trong terminal, thường là `http://localhost:8501`.

## Cách sử dụng

1. Tải lên một hoặc nhiều PDF ở thanh bên.
2. Chọn chiến lược chia đoạn, kích thước đoạn, độ chồng lấn và Top-K; bật reranker nếu cần.
3. Nhấn **Xử lý tài liệu** và chờ tạo hoặc nạp lại chỉ mục.
4. Nhập câu hỏi về nội dung tài liệu.
5. Xem câu trả lời, trích dẫn dạng `[S1]`, tên tệp và số trang; mở các mục chi tiết để kiểm tra ngữ cảnh và kết quả truy xuất.

Thông số mặc định: `recursive`, kích thước đoạn **750 ký tự**, chồng lấn **100 ký tự**, **Top-K = 6**, tắt reranker. Khi thay đổi tài liệu hoặc cấu hình chia đoạn, nhấn lại **Xử lý tài liệu**.

## Cấu trúc dự án

```text
studyrag/
├── app.py                         # Giao diện Streamlit
├── requirements.txt               # Thư viện Python
├── .gitignore
├── README.md
├── studyrag/
│   ├── __init__.py
│   ├── documents.py               # Trích xuất và làm sạch văn bản PDF
│   ├── chunking.py                # Chia đoạn fixed / recursive
│   ├── search.py                  # BM25, FAISS, RRF và reranker
│   ├── storage.py                 # Lưu và nạp chỉ mục cục bộ
│   ├── generation.py              # Gọi Gemini và kiểm tra trích dẫn
│   └── pipeline.py                # Điều phối quy trình RAG
├── evaluation/
│   ├── evaluate_retrieval.py      # Đánh giá Top-3 theo trang
│   ├── StudyRAG_15_cau_danh_gia_MMT.xlsx
│   └── results/                   # Kết quả CSV
├── tests/                         # Kiểm thử tự động
└── data/
    └── indexes/                   # Chỉ mục sinh ra khi xử lý tài liệu
```

## Kiểm thử

Sau khi cài các thư viện, chạy từ thư mục gốc:

```bash
python -m pytest
```

## Đánh giá truy xuất

Script đánh giá dùng bộ câu hỏi Excel đi kèm và cần PDF tương ứng do bạn cung cấp. Chỉ định đường dẫn PDF để tránh chọn nhầm tài liệu:

```bash
python evaluation/evaluate_retrieval.py --pdf "duong-dan/tai-lieu.pdf" --strategy both
```

Đổi `both` thành `fixed` hoặc `recursive` để chạy riêng từng chiến lược. Có thể đánh giá một số câu hỏi:

```bash
python evaluation/evaluate_retrieval.py --pdf "duong-dan/tai-lieu.pdf" --strategy recursive --question-ids Q05 Q06
```

Kết quả được ghi vào `evaluation/results/`, gồm các tệp `{strategy}_top3.csv` và `{strategy}_summary.csv`. Script gọi Gemini để sinh câu trả lời nên cần cấu hình API key và có thể sử dụng quota của dịch vụ.

Các chỉ số Page Hit@3, Page Precision proxy@3 và Page Recall proxy@3 dựa trên nhãn **trang PDF**, không phải Precision/Recall chuẩn ở mức chunk. Trạng thái `answered` cho biết phản hồi vượt qua kiểm tra cấu trúc và trích dẫn, không bảo đảm nội dung đúng hoặc đầy đủ.

## Dữ liệu và giới hạn

- PDF cần có lớp văn bản. Ứng dụng chưa tích hợp OCR; PDF scan cần được OCR trước khi tải lên.
- Văn bản trích xuất, các đoạn và chỉ mục FAISS được lưu tại `data/indexes/<corpus_key>/`. Nút **Xóa phiên** xóa trạng thái phiên trong giao diện, không xóa các chỉ mục trên ổ đĩa.
- Embedding, tìm kiếm và reranker chạy cục bộ. Khi hỏi đáp, câu hỏi và ngữ cảnh truy xuất được gửi đến Google Gemini.
- Lần đầu xử lý có thể chậm do tải mô hình; bật reranker sẽ cần thêm mô hình và thời gian xử lý.
- Chất lượng câu trả lời phụ thuộc vào văn bản PDF, cách chia đoạn, kết quả truy xuất và model Gemini. Hãy đối chiếu trích dẫn với tài liệu gốc.

## Trước khi đưa lên Git

`.gitignore` hiện đã loại trừ `.env`, môi trường ảo và Python cache. Thư mục `data/` hiện **chưa bị loại trừ**.

Chỉ mục có thể chứa văn bản tài liệu cá nhân và các tệp vector lớn. Nếu không muốn chia sẻ dữ liệu sinh ra, thêm các dòng sau vào `.gitignore` trước khi commit:

```gitignore
data/indexes/
evaluation/results/
```

Kiểm tra cả PDF và dữ liệu đánh giá trước khi công khai repository; chỉ đưa lên những tài liệu bạn có quyền chia sẻ. Quy tắc ignore không tự loại bỏ tệp đã được Git theo dõi hoặc dữ liệu đã có trong lịch sử commit.
