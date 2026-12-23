# LN Translator Local

Công cụ hỗ trợ dịch **Light Novel Nhật–Việt** chạy local trên máy cá nhân (**Python + SQLite + Streamlit**). Chương trình được thiết kế tách lớp `core/` độc lập, gồm **2 ứng dụng Streamlit tách riêng**:

- **`app_local.py` (cổng `8501`)** — Bàn làm việc dịch thuật & biên tập song ngữ chi tiết (theo chương/trang/đoạn, quản lý Glossary, Hồ sơ nhân vật, đọc chữ trên ảnh minh họa, chuốt văn, Trợ lý AI hỏi đáp thanh bên, xuất EPUB và xuất tập dữ liệu fine-tune JSONL).
- **`auto_translate_app.py` (cổng `8502`)** — Trình **dịch tự động trọn cuốn 1-click** chạy độc lập với SQLite và thư mục xuất riêng (`data/auto_books/`), không làm thay đổi dữ liệu hay code của app dịch tay chính.

---

## Cấu trúc dự án

```text
ln-translator-local/
├── core/
│   ├── __init__.py
│   ├── database.py          # Tầng SQLite (series, chapters, paragraphs, glossary, Translation Memory)
│   ├── epub_parser.py       # Đọc EPUB tiếng Nhật, xóa furigana <rt>, tách chương Light Novel & trích ảnh
│   ├── glossary.py          # Khớp thuật ngữ ưu tiên dài nhất & highlight HTML an toàn (XSS-safe)
│   ├── epub_exporter.py     # Đóng gói EPUB tiếng Việt kèm ảnh minh họa & chú thích chữ trên ảnh
│   ├── dataset_exporter.py  # Xuất các chương đã duyệt ('done') ra ChatML JSONL để fine-tune QLoRA
│   └── ai_helper.py         # Điều phối đa nhà cung cấp AI, streaming, chuốt văn, Vision OCR & Trợ lý chat
├── data/
│   ├── raw_epubs/           # Chứa file EPUB tiếng Nhật gốc (app chính)
│   ├── exported_epubs/      # Chứa file EPUB tiếng Việt xuất ra (app chính)
│   ├── series_images/       # Ảnh minh họa trích từ EPUB theo từng bộ truyện
│   ├── novel.db             # Database SQLite của app dịch tay chính
│   └── auto_books/          # Dữ liệu tách riêng của trình dịch tự động trọn cuốn (auto_novel.db, exported_epubs/)
├── tests/                   # Bộ kiểm thử unittest (AI, EPUB parser/exporter, DB, Glossary, Dataset, UI smoke)
├── app_local.py             # Giao diện chính: Thư viện, Dịch Song Ngữ, Glossary & Trợ lý AI thanh bên
├── auto_translate_app.py    # Giao diện độc lập: Dịch tự động trọn bộ 1 cuốn EPUB + Resume + Xuất Song ngữ
├── start.bat                # Nhấp đúp mở nhanh app chính (cổng 8501)
├── start_auto.bat           # Nhấp đúp mở nhanh trình dịch trọn cuốn (cổng 8502)
├── .env.example             # Mẫu cấu hình API Key, Base URL & Model
├── .gitignore
└── requirements.txt
```

---

## Tính năng nổi bật

### 1. Nhập & Tách chương chuẩn Light Novel ([core/epub_parser.py](core/epub_parser.py))
- Tự động đọc siêu dữ liệu sách (tên gốc JP, tên Việt, tác giả, người minh họa, ngày phát hành, ngày lên kệ), lưu `Character Sheet` và `Văn phong mẫu`.
- Xóa thẻ furigana (`<rt>` / `<rp>`), giữ đúng thứ tự spine, trích toàn bộ ảnh minh họa ra thư mục riêng theo bộ truyện.
- Xử lý cấu trúc đặc thù Light Novel (ảnh bìa, tranh màu đầu sách, `Mở đầu`, `Chương`, `Kết thúc`, `Lời bạt`); hỗ trợ **AI Vision quét ảnh Mục lục** khi EPUB chỉ có mục lục dạng ảnh, hoặc nhập danh sách tên chương tùy chỉnh và **phân chia lại chương mà vẫn giữ nguyên các đoạn đã dịch**.

### 2. Điều phối AI đa nhà cung cấp ([core/ai_helper.py](core/ai_helper.py))
- Hỗ trợ 4 nhà cung cấp:
  - **Ollama (Local GPU - 0đ)** — gọi native `/api/chat` với `num_ctx=8192`.
  - **Google Gemini** (`google-genai`) — hỗ trợ tùy chỉnh mức suy luận (`Thinking`: `minimal`, `low`, `medium`, `high`; mặc định `low`), tự fallback sang `gemini-2.5-flash` khi gặp timeout `504`.
  - **OpenAI (ChatGPT)** (`gpt-4o-mini`, `gpt-4.1-mini`...).
  - **Tương thích OpenAI / Proxy** (DeepSeek, OpenRouter, LM Studio, Portal tùy chỉnh...) — tự chuẩn hóa endpoint `/v1/chat/completions`, xử lý phản hồi multi-JSON / NDJSON / SSE, và tích hợp sẵn danh sách model mở rộng (`deepseek-chat`, `gpt-5.6-*`, `gpt-6.*-luna/terra/sol/astra`...).
- **Tự nạp từ `.env`:** Tự đọc `GEMINI_API_KEY`, `OPENAI_API_KEY`, `CUSTOM_AI_API_KEY`, `CUSTOM_AI_BASE_URL`, `CUSTOM_AI_MODEL` mà không cần dán lại mỗi lần mở app.
- **Một hub cấu hình chính + tùy chỉnh từng mục:** Chọn AI mặc định toàn app tại **`🤖 Trợ lý AI (Dịch & Biên tập)`** ở thanh bên, hoặc ghi đè **`🎛️ Chọn AI / Model riêng`** cho từng tác vụ Thư viện, từng đoạn văn, từng ảnh hay khung Trợ lý chat.

### 3. Quy trình dịch & biên tập chất lượng cao ([app_local.py](app_local.py))
- **Tiền xử lý 0 token:** Tự bỏ qua ảnh/ký tự ngăn cách và tái sử dụng các câu trùng khớp trong **Translation Memory** của bộ truyện.
- **Giữ văn phong & xưng hô nhất quán:** Tự động lọc **Glossary** xuất hiện trong cụm, kẹp `Character Sheet`, `Văn phong mẫu`, tối đa **5 đoạn trước** (JP+VI), **3 đoạn sau** (JP), bối cảnh cảnh đang dịch, đồng bộ kiểu ngoặc thoại (`「...」`, `"..."`, `«...»`) và xử lý thuật ngữ.
- **Streaming chống lỗi & Tự sửa:** Phát từng đoạn qua thẻ `<<<key>>>` với bộ đệm giữ biên thẻ an toàn; phát hiện stream ngắt giữa chừng hoặc cắt độ dài (`finish_reason=length`) trước khi ghi DB; tự retry sửa lỗi nếu AI trả lặp nguyên văn, sót chữ Hán/Nhật hoặc từ ngoại lai chưa dịch.
- **Biên tập 2 lượt & OCR tranh minh họa:** Hỗ trợ **`🪄 AI chuốt văn trang này`** / **`🪄 AI sửa đoạn`**, **`✨ AI quét tên nhân vật & Glossary`**, cảnh báo từ Katakana lặp lại chưa đăng ký, và dùng AI Vision đọc chữ Nhật (kể cả chữ dọc *tategaki*) trên tranh minh họa thành **chú thích riêng dưới ảnh** (không đè chữ lên ảnh).
- **Trợ lý AI ở thanh bên (`💬 Hỏi nhanh Trợ lý AI`):** Tra nhanh nghĩa câu/xưng hô, gợi ý Glossary hoặc chẩn đoán lỗi app ngay khi đang dịch; hỗ trợ **đính kèm ảnh** (ảnh chụp màn hình lỗi hoặc tranh/trang tiếng Nhật) và tự chuyển model Vision trên Ollama khi cần.

### 4. Dịch tự động trọn cuốn độc lập ([auto_translate_app.py](auto_translate_app.py))
- Chạy ở giao diện riêng (cổng `8502`), lưu dữ liệu biệt lập trong `data/auto_books/auto_novel.db` (SQLite WAL).
- Tự động chạy trọn quy trình: **Quét ảnh Mục lục (nếu thiếu mục lục chữ) → Tự trích Glossary & Character Sheet → Dịch tên sách & chương → Dịch tuần tự toàn bộ các chương → (Tùy chọn) Đọc chữ trên tranh minh họa → Đóng gói EPUB tiếng Việt** (kèm tùy chọn **EPUB Song ngữ Nhật–Việt** và xuất tập dữ liệu train với 4 định dạng: **JSONL đơn giản `{"jp", "vi"}`**, **CSV mở Excel**, **JSONL Alpaca ngắn**, hoặc **ChatML JSONL**).
- Chạy nền với cập nhật tiến độ mỗi 2 giây, hỗ trợ **Tạm dừng an toàn / Dịch tiếp**, tự backoff retry khi gặp `429`/`502`/`504`, tự tách cụm lỗi xuống từng đoạn riêng lẻ để tránh mất tiến độ, và có nút **`🧾 Xuất file Train`** ngay trên từng sách đã dịch xong (0 token, không cần dịch lại).

### 5. Xuất EPUB & Tập dữ liệu huấn luyện ([core/epub_exporter.py](core/epub_exporter.py), [core/dataset_exporter.py](core/dataset_exporter.py))
- Đóng gói file `.epub` tiếng Việt hoàn chỉnh, nhúng ảnh minh họa gốc kèm chú thích bên dưới.
- Xuất file `.jsonl` chuẩn ChatML từ các chương đánh dấu `done` để làm dữ liệu fine-tune (QLoRA) trên Colab/Kaggle.

---

## Cài đặt & Chạy trên Windows

1. **Tạo môi trường ảo và cài thư viện:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   *(Nếu dùng thêm Ollama local 0đ: cài Ollama trên Windows, bật `ollama serve`, rồi tải model ví dụ `ollama pull qwen2.5:7b` và `ollama pull qwen2.5vl:7b` cho đọc ảnh.)*

2. **Cấu hình `.env` (tùy chọn khi dùng Cloud API / Proxy):**
   - Tạo file `.env` từ [.env.example](.env.example) và điền key/endpoint cần dùng.

3. **Chạy toàn bộ bộ kiểm thử tự động (`unittest`):**
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```

4. **Mở giao diện chương trình:**
   - **Bàn làm việc Dịch & Biên tập song ngữ (chính, cổng `8501`):**
     ```powershell
     .\.venv\Scripts\python.exe -m streamlit run app_local.py
     ```
     Hoặc nhấp đúp `start.bat`.
   - **Trình Dịch tự động trọn cuốn (độc lập, cổng `8502`):**
     ```powershell
     .\.venv\Scripts\python.exe -m streamlit run auto_translate_app.py --server.port 8502
     ```
     Hoặc nhấp đúp [start_auto.bat](start_auto.bat). Hai giao diện có thể mở song song cùng lúc mà không xung đột dữ liệu hay cổng.
