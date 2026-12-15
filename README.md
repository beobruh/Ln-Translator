# LN Translator Local

Công cụ hỗ trợ dịch Light Novel chạy local trên máy cá nhân (Python + SQLite + Streamlit), thiết kế tách lớp `core/` độc lập để dễ nâng cấp thành Web App về sau.

## Cấu trúc dự án

```text
ln-translator-local/
├── core/
│   ├── __init__.py
│   ├── database.py       # Tầng SQLite (series, chapters, paragraphs, glossary)
│   ├── epub_parser.py    # Đọc EPUB tiếng Nhật, xóa furigana <rt>, tách chương/đoạn
│   ├── glossary.py       # Tìm & highlight thuật ngữ trong văn bản nguồn
│   ├── epub_exporter.py  # Đóng gói các chương đã dịch ra file .epub tiếng Việt
│   └── ai_helper.py      # AI dịch nháp theo batch, Glossary động & ngữ cảnh
├── data/
│   ├── raw_epubs/        # Chứa file EPUB tiếng Nhật gốc
│   └── exported_epubs/   # Chứa file EPUB tiếng Việt xuất ra
├── tests/                # Unit tests bằng unittest
├── app_local.py          # Giao diện local (Streamlit)
├── start.bat             # Nhấp đúp để mở nhanh trên Windows
├── .env.example
├── .gitignore
└── requirements.txt
```

## Cài đặt & Chạy trên Windows

1. Tạo và kích hoạt môi trường ảo (dùng đường dẫn Python thật nếu `python` bị trỏ vào Windows Store):
   ```powershell
   C:\Users\huytr\AppData\Local\Python\bin\python.exe -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt 
   ```

2. Chạy kiểm thử toàn bộ tầng lõi:
   ```powershell
   python.exe -m unittest discover -s tests -v
   ```

3. Mở giao diện dịch Light Novel local:
   ```powershell
   python -m streamlit run app_local.py  
   ```
   Hoặc nhấp đúp trực tiếp vào file `start.bat`.

## Tích hợp AI dịch nháp (Đa nhà cung cấp)
- Tạo file `.env` từ [.env.example](.env.example) và điền key tương ứng (`GEMINI_API_KEY`, `OPENAI_API_KEY`, hoặc `CUSTOM_AI_API_KEY` + `CUSTOM_AI_BASE_URL`), hoặc nhập trực tiếp trong mục **🤖 Trợ lý AI** ở thanh bên.
- Hỗ trợ chuyển đổi nhanh giữa **Google Gemini** (tùy chỉnh mức suy luận `low` / `medium`), **OpenAI (ChatGPT)** và các endpoint tương thích OpenAI (Ollama local, DeepSeek, OpenRouter...).
- Khi bấm **✨ AI dịch nháp trang này**, hệ thống:
  1. Tự bỏ qua ảnh/ký tự ngăn cảnh và tái sử dụng bản dịch trùng khớp sẵn có trong bộ truyện (0 token).
  2. Tự lọc chỉ các thuật ngữ Glossary xuất hiện trong trang đó, kẹp thêm **Character Sheet** (quy tắc xưng hô) và tối đa 3 đoạn dịch liền trước.
  3. Gom cụm linh hoạt theo ngân sách ký tự (`~2.500` ký tự / tối đa `20` đoạn mỗi lần gọi) và **stream từng câu** trực tiếp lên màn hình.
