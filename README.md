# 🎬 YouTube Video Automation Agent (Mobile-Lite v1.1)

Hệ thống tự động hóa sản xuất, kiểm định chất lượng (Auto QA), duyệt nháp và hẹn giờ đăng video YouTube (**Shorts 9:16** & **Long-form 16:9**) chạy trực tiếp trên điện thoại **Android (Termux / PRoot-Distro ARM64)** thông qua giao diện điều khiển **Discord Bot**.

Được thiết kế theo kiến trúc **Single-Process Asyncio** siêu nhẹ: toàn bộ Discord Bot, máy chủ callback Google OAuth, pipeline dựng video LangGraph + FFmpeg và bộ lập lịch nền `APScheduler` vận hành thống nhất trong **một tiến trình Python duy nhất** — không cần Docker, PostgreSQL, Redis hay S3.

---

## ✨ Tính năng nổi bật

- 📱 **Tối ưu hóa phần cứng Android Termux:** Khóa đồng thời `asyncio.Semaphore(1)` đảm bảo chỉ dựng tối đa 1 video tại một thời điểm (chống tràn RAM / OOM), tự động giữ CPU bằng `termux-wake-lock` / `termux-wake-unlock`, và chỉ dùng `/sdcard/YT_Agent/tmp` làm bộ nhớ đệm tạm thời.
- 🔄 **Quy trình 2 bước nghiêm ngặt (Strict Two-Step Workflow):**
  1. **Tạo & Xem trực tiếp trên Discord (`/make-vid`):** Dựng video cục bộ và đính kèm thẳng tệp `.mp4` vào Thread riêng của Discord để xem ngay trên điện thoại — **chưa** tải lên Google Drive khi chưa duyệt.
  2. **Phê duyệt lưu Drive & Lên lịch YouTube tách biệt (`/schedule-vid`):** Chỉ khi bấm **`[ ✓ Phê duyệt & Tải lên Drive ]`**, hệ thống mới tải bộ 4 tệp nháp (`video.mp4`, `thumbnail.jpg`, `subtitles.srt`, `storyboard.json`) lên Google Drive (`YT_Agent/{job_id}`). Sau đó lệnh `/schedule-vid` mới đẩy video lên YouTube ở chế độ hẹn giờ (`private` + `publishAt` + custom thumbnail).
- 🧠 **Gợi ý ý tưởng chống trùng lặp (`/suggest-ideas`):** Đối chiếu 50 video gần nhất trên kênh (`youtube_videos`) + lịch sử gợi ý, đề xuất 4 góc nhìn khác biệt kèm nút tạo nhanh 1 chạm (`🎬 Tạo #1`–`#4`) và nút **`🔄 Tạo lại (Regenerate)`**.
- 🎚️ **Dựng phim & Xử lý âm thanh chuẩn YouTube bằng FFmpeg:**
  - Ghép cảnh từ kho **Pixabay / Pexels** (tự động chuyển sang hiệu ứng **Ken Burns zoom/pan** nếu API kho video lỗi hoặc hết hạn mức).
  - Trộn giọng đọc AI (**Edge-TTS** miễn phí hoặc **ElevenLabs**) với nhạc nền không bản quyền kèm **Sidechain Auto-Ducking (`-20dB` khi có giọng nói)** và chuẩn hóa âm lượng tổng thể về **`-14 LUFS`** (`loudnorm` EBU R128).
  - Đóng cứng phụ đề `.srt` khớp mili-giây vào vùng an toàn (Safe Area) của YouTube Shorts và trích xuất `thumbnail.jpg` độ tương phản cao.
- 🔍 **Auto QA & Quota Guard:** Kiểm định đầu ra tự động bằng `ffprobe` + `ebur128` + `silencedetect` (kiểm tra luồng H.264/AAC, thời lượng Shorts `<= 59s`, độ lớn LUFS, tỉ lệ khoảng lặng) và bảo vệ hạn mức YouTube Data API v3 với trần an toàn **9,000 / 10,000 units/ngày**.
- 🔐 **Bảo mật OAuth 2.0:** Gộp chung 3 quyền (`youtube.upload`, `youtube.readonly`, `drive.file`) trong một lần đăng nhập, mã hóa token bằng **Fernet (`cryptography`)** trước khi lưu vào SQLite và tự động làm mới (`refresh_token`) khi hết hạn.

---

## 🗺️ Kiến trúc & Sơ đồ các Workflow

### 1. Tổng quan luồng hoạt động (Two-Step Production & Scheduling)

```mermaid
flowchart TD
    A["Discord: /suggest-ideas hoặc /make-vid"] --> B["Tạo Thread riêng: 🎬 vid_xxxxxx"]
    B --> C["LangGraph StateGraph (data/checkpoints.db)"]

    subgraph Pipeline["VideoPipeline (Semaphore(1) + Termux Wake-Lock)"]
        C --> S1["Stage 1: LLM Storyboard (Gemini / OpenAI) - Loại trừ video trùng"]
        S1 --> S2["Stage 2: Edge-TTS / ElevenLabs - Thu âm từng cảnh & tạo .srt"]
        S2 --> S3["Stage 3: Stock Pixabay / Pexels (Fallback: FFmpeg Ken Burns)"]
        S3 --> S4["Stage 4: FFmpeg Render (-20dB Auto-Ducking, -14 LUFS, Safe Subtitles, Thumbnail)"]
        S4 --> S5["Stage 5: Auto QA (ffprobe + ebur128: H.264/AAC, Shorts <= 59s, LUFS)"]
    end

    S5 --> D["Gửi trực tiếp file .mp4 vào Discord Thread (AWAITING_APPROVAL - Chưa lên Drive)"]
    D --> E{"Người dùng bấm nút duyệt"}

    E -- "✓ Phê duyệt & Tải lên Drive" --> F["Tải video.mp4, thumbnail.jpg, subtitles.srt, storyboard.json lên Drive (APPROVED)"]
    E -- "✏️ Yêu cầu sửa" --> G["Mở Modal nhập góp ý -> Tăng human_rev_count & dựng lại v+1"]
    G --> C
    E -- "✖ Hủy bỏ" --> H["Đánh dấu CANCELLED"]

    F --> I["Discord: /schedule-vid job_id publish_at"]
    I --> J["Kiểm tra APPROVED + Quota Guard + Slot Gap -> Resumable Upload YouTube (SCHEDULED)"]
    J --> K["Background AsyncIOScheduler: Xác minh video lên PUBLIC & dọn file tạm >24h"]
```

### 2. Chi tiết 8 Workflow trong hệ thống

1. **Khởi tạo DB & Bảo mật (`src/db.py`, `src/security.py`, `src/config.py`):**
   - `data/agent.db`: 5 bảng SQLite ở chế độ WAL (`channels`, `youtube_videos`, `video_jobs`, `publish_schedules`, `daily_quota`).
   - `data/checkpoints.db`: Lưu trữ trạng thái từng bước của LangGraph `AsyncSqliteSaver`.
   - Mã hóa đối xứng Fernet cho toàn bộ Google OAuth JSON token.
2. **Liên kết đa kênh OAuth 2.0 (`src/integrations/google_oauth.py`):**
   - Lệnh `/channel-add` mở máy chủ tạm thời `aiohttp` tại `http://localhost:8080/oauth/callback` trong 5 phút, xin 3 scopes (`youtube.upload`, `youtube.readonly`, `drive.file`), khởi tạo thư mục `YT_Agent` trên Google Drive và lưu token đã mã hóa vào bảng `channels`.
3. **Đồng bộ dữ liệu kênh (`src/integrations/youtube_client.py`):**
   - Lệnh `/sync-yt` đồng bộ số người đăng ký, tổng số video, tiêu đề, tags, lượt xem (`views`), thời lượng (`duration_sec`) và lịch hẹn giờ (`scheduled_publish_at`) vào bảng `youtube_videos`.
4. **Sản xuất & Duyệt video 2 bước (`src/video_pipeline.py`, `src/bot.py`):**
   - `/make-vid` chạy 5 bước cục bộ, cập nhật thanh tiến độ theo thời gian thực trong Thread, tải trực tiếp tệp `.mp4` lên Discord và hiển thị thẻ duyệt 3 nút bền vững (`DynamicItem` hoạt động xuyên suốt cả khi khởi động lại Bot).
5. **Hẹn giờ xuất bản chuyên biệt (`/schedule-vid`):**
   - Chỉ nhận các job đã `APPROVED`. Hỗ trợ nhập ngày giờ cụ thể (`YYYY-MM-DD HH:MM`) hoặc gõ `auto` để hệ thống tự chọn khung giờ trống kế tiếp. Tải lên bằng giao thức Resumable Upload (`private` + `publishAt` chuẩn ISO-8601 UTC) kèm ảnh thu nhỏ `thumbnail.jpg`.
6. **Cấu hình lịch kênh & Chống trùng giờ (`src/slot_calculator.py`):**
   - `/schedule-setup` lưu các ngày ưu tiên (`MON,WED,FRI`), khung giờ vàng (`19:00,20:30`) và khoảng cách tối thiểu giữa 2 video (`min_gap`, ví dụ `18` giờ) vào `channels.schedule_policy_json` để ngăn đăng chồng chéo.
7. **Động cơ gợi ý ý tưởng thông minh (`/suggest-ideas`):**
   - Đọc lịch sử kênh để tránh lặp chủ đề, chia đều 4 hướng nội dung khác nhau và cung cấp nút `🎬 Tạo #1`–`#4` cùng nút `🔄 Tạo lại (Regenerate)` ngay trên cùng một thẻ tin nhắn.
8. **Giám sát, Hạn mức & Dọn dẹp (`src/scheduler.py`, `src/bot.py`):**
   - `/job-status`, `/quota-status`, `/cancel-job` kết hợp cùng `AgentBackgroundScheduler` chạy ngầm kiểm tra trạng thái video đến giờ công chiếu (15 phút/lần), đồng bộ kênh định kỳ (6 giờ/lần) và xóa thư mục tạm quá 24 giờ trong `/sdcard/YT_Agent/tmp/`.

---

## 📂 Cấu trúc thư mục dự án

```text
yt-agent-mobile/
├── .env.example                # Mẫu cấu hình biến môi trường (không chứa khóa thật)
├── .gitignore                  # Loại trừ .env, .venv/, data/*.db, client_secret.json, file media
├── README.md                   # Tài liệu hướng dẫn cài đặt, cấu hình & vận hành
├── requirements.txt            # Danh sách thư viện Python tương thích ARM64 / Termux
├── run.py                      # Điểm khởi chạy hợp nhất (Discord Bot + AsyncIOScheduler)
├── data/                       # Lưu agent.db, checkpoints.db, client_secret.json (gitignored)
│   └── .gitkeep
├── scripts/
│   ├── setup_termux.sh         # Script cài gói hệ thống Termux/PRoot, tạo /sdcard/YT_Agent/tmp & .venv
│   └── test_connections.py     # Script kiểm tra kết nối toàn diện 7 thành phần ([PASS]/[FAIL])
└── src/
    ├── __init__.py
    ├── api_diagnostics.py      # Bắt lỗi API minh bạch (mã HTTP, dòng code, JSON gốc) & /check-apis
    ├── config.py               # Nạp & kiểm tra biến môi trường bằng Pydantic Settings
    ├── db.py                   # Quản lý SQLite bất đồng bộ (5 bảng + tự động migrate + checkpoints.db)
    ├── security.py             # Mã hóa / giải mã OAuth token bằng Fernet
    ├── slot_calculator.py      # Tính toán khung giờ đăng tiếp theo & kiểm tra va chạm min_gap
    ├── video_pipeline.py       # Pipeline dựng video 5 bước (LangGraph + FFmpeg + Auto QA)
    ├── scheduler.py            # Tác vụ nền APScheduler (xác minh lịch đăng, sync kênh, dọn file tạm)
    ├── bot.py                  # Giao diện Discord Bot (11 slash commands, Threads, Modals, Views)
    └── integrations/
        ├── __init__.py
        ├── google_oauth.py     # Máy chủ OAuth 2.0 cục bộ (aiohttp localhost:8080/oauth/callback)
        ├── image_client.py     # Client sinh ảnh AI 9:16 / 16:9 & thumbnail (Gemini Image + fallback)
        ├── youtube_client.py   # Wrapper YouTube Data API v3 (sync kênh, resumable upload, thumbnail)
        ├── gdrive_client.py    # Wrapper Google Drive API v3 (tạo thư mục YT_Agent, lưu bộ tệp duyệt)
        ├── llm_client.py       # Client LLM đa nhà cung cấp (mặc định Google Gemini, hỗ trợ OpenAI)
        ├── tts_client.py       # Client TTS đa nhà cung cấp (mặc định Edge-TTS miễn phí, hỗ trợ ElevenLabs)
        └── stock_client.py     # Client kho video (mặc định Pixabay, hỗ trợ Pexels cho clip 9:16 & 16:9)
```

---

## 🚀 Cài đặt trên Android Termux

### Bước 1: Cấp quyền bộ nhớ cho Termux
Mở ứng dụng **Termux** trên điện thoại Android và chạy lệnh sau để cho phép truy cập `/sdcard`:
```bash
termux-setup-storage
```

### Bước 2: Tải mã nguồn & Chạy script cài đặt tự động
```bash
git clone https://github.com/Seaw25-dong/Youtube_AI_Agent.git yt-agent-mobile
cd yt-agent-mobile
chmod +x scripts/setup_termux.sh
./scripts/setup_termux.sh
```
Script `setup_termux.sh` sẽ tự động:
1. Nhận diện môi trường **Termux gốc (`pkg`)** hoặc **PRoot-Distro Debian/Ubuntu (`apt-get`)** để cài đặt `python`, `ffmpeg`, `libjpeg-turbo`, `zlib`, `rust`, `binutils`, `termux-api`.
2. Tạo thư mục nháp `/sdcard/YT_Agent/tmp` và thư mục `data/`.
3. Khởi tạo môi trường ảo `.venv` và cài đặt toàn bộ gói trong `requirements.txt`.
4. Tạo tệp `.env` từ `.env.example` (nếu chưa tồn tại).

---

## ⚙️ Hướng dẫn cấu hình `.env` & Google OAuth

Sao chép tệp mẫu nếu bạn chưa có `.env`:
```bash
cp .env.example .env
chmod 600 .env
```

### 1. Tạo khóa mã hóa `FERNET_MASTER_KEY`
Chạy lệnh một dòng sau để sinh khóa Fernet 32-byte ngẫu nhiên và dán kết quả vào `FERNET_MASTER_KEY=` trong `.env`:
```bash
.venv/bin/python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

### 2. Bảng giải thích chi tiết các biến trong `.env`

| Biến môi trường | Bắt buộc | Giá trị mặc định | Mô tả & Cách lấy |
| :--- | :---: | :--- | :--- |
| `DISCORD_BOT_TOKEN` | **Có** | _(trống)_ | Token của Bot lấy tại [Discord Developer Portal](https://discord.com/developers/applications) ➔ mục **Bot** ➔ **Reset/Copy Token**. Mời bot vào server với quyền `bot` + `applications.commands`. |
| `DISCORD_GUILD_ID` | Khuyên dùng | _(trống)_ | ID Server Discord của bạn (Bật _Developer Mode_ trong Discord ➔ Chuột phải/nhấn giữ biểu tượng Server ➔ **Copy Server ID**). Giúp 11 lệnh slash hiện **ngay lập tức** thay vì chờ 1 giờ đồng bộ toàn cầu. |
| `FERNET_MASTER_KEY` | **Có** | _(trống)_ | Khóa bí mật dùng để mã hóa/giải mã Google OAuth token trong SQLite. Tuyệt đối không xóa hoặc đổi khóa sau khi đã liên kết kênh (nếu đổi phải chạy lại `/channel-add`). |
| `GOOGLE_CLIENT_SECRETS_FILE` | **Có** | `./data/client_secret.json` | Đường dẫn tới tệp JSON OAuth 2.0 tải từ Google Cloud Console (xem hướng dẫn bên dưới). |
| `GOOGLE_OAUTH_HOST` | Không | `127.0.0.1` | Địa chỉ lắng nghe cục bộ của máy chủ nhận mã OAuth callback. |
| `GOOGLE_OAUTH_PORT` | Không | `8080` | Cổng lắng nghe OAuth callback cục bộ. |
| `GOOGLE_OAUTH_REDIRECT_URI` | Không | `http://localhost:8080/oauth/callback` | Redirect URI dùng trong luồng đăng nhập Google trên trình duyệt điện thoại. |
| `GDRIVE_ROOT_FOLDER_NAME` | Không | `YT_Agent` | Tên thư mục gốc tự động tạo trên Google Drive để chứa các thư mục con của từng video đã duyệt. |
| `LLM_PROVIDER` | **Có** | `gemini` | Nhà cung cấp AI viết kịch bản & gợi ý ý tưởng (`gemini` hoặc `openai`). |
| `GEMINI_API_KEY` | Nếu dùng Gemini | _(trống)_ | Khóa API lấy tại [Google AI Studio](https://aistudio.google.com/apikey) hoặc Google Cloud Console. |
| `GEMINI_MODEL` | Không | `gemini-3.5-flash-lite` | Tên model Gemini sử dụng. |
| `OPENAI_API_KEY` | Nếu dùng OpenAI | _(trống)_ | Khóa API từ OpenAI Platform (chỉ bắt buộc khi đặt `LLM_PROVIDER=openai`). |
| `OPENAI_MODEL` | Không | `gpt-4o-mini` | Tên model OpenAI sử dụng. |
| `TTS_PROVIDER` | Không | `edge` | Nhà cung cấp giọng đọc AI: `edge` (**miễn phí 100%**, không cần API key) hoặc `elevenlabs`. |
| `EDGE_TTS_VOICE` | Không | `en-US-ChristopherNeural` | Giọng đọc mặc định của Microsoft Edge Neural TTS (tự động chuyển sang `vi-VN-NamMinhNeural` khi kịch bản là tiếng Việt). |
| `ELEVENLABS_API_KEY` | Nếu dùng ElevenLabs | _(trống)_ | Khóa API ElevenLabs (chỉ cần khi đặt `TTS_PROVIDER=elevenlabs`). |
| `ELEVENLABS_VOICE_ID` | Không | `JBFqnCBsd6RMkjVDRZzb` | Voice ID của ElevenLabs. |
| `STOCK_PROVIDER` | **Có** | `pixabay` | Nguồn tìm video nền miễn phí bản quyền: `pixabay` hoặc `pexels`. |
| `PIXABAY_API_KEY` | Nếu dùng Pixabay | _(trống)_ | Khóa API miễn phí lấy tại [Pixabay API Docs](https://pixabay.com/api/docs/). |
| `PEXELS_API_KEY` | Nếu dùng Pexels | _(trống)_ | Khóa API miễn phí lấy tại [Pexels API](https://www.pexels.com/api/) (dùng khi đặt `STOCK_PROVIDER=pexels`). |
| `LOCAL_TMP_DIR` | Không | `/sdcard/YT_Agent/tmp` | Thư mục nháp trên bộ nhớ máy dùng khi dựng FFmpeg (tự động fallback sang `./data/tmp` nếu chưa cấp quyền `/sdcard`). |
| `DATABASE_PATH` | Không | `./data/agent.db` | Đường dẫn tệp cơ sở dữ liệu SQLite chính. |
| `CHECKPOINTS_DB_PATH` | Không | `./data/checkpoints.db` | Đường dẫn tệp SQLite lưu checkpoint của LangGraph. |
| `LOG_LEVEL` | Không | `INFO` | Mức độ ghi log (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |

### 3. Thiết lập Google Cloud OAuth 2.0 (`./data/client_secret.json`)
1. Truy cập [Google Cloud Console](https://console.cloud.google.com/), tạo một Project mới.
2. Vào **APIs & Services ➔ Library**, tìm và bật (**Enable**) 2 API sau:
   - **YouTube Data API v3**
   - **Google Drive API**
3. Vào **APIs & Services ➔ OAuth consent screen**:
   - Chọn **External**, điền tên ứng dụng và email.
   - Thêm 3 scopes: `.../auth/youtube.upload`, `.../auth/youtube.readonly`, `.../auth/drive.file`.
   - Tại mục **Test users**, bấm **Add Users** và thêm chính địa chỉ Gmail sở hữu kênh YouTube của bạn.
4. Vào **APIs & Services ➔ Credentials ➔ Create Credentials ➔ OAuth client ID**:
   - Chọn Application type là **Desktop app** (hoặc **Web application** với Authorized redirect URI là `http://localhost:8080/oauth/callback`).
   - Tải tệp JSON về điện thoại và chép vào đúng đường dẫn `./data/client_secret.json`:
     ```bash
     cp /sdcard/Download/client_secret*.json ./data/client_secret.json
     chmod 600 ./data/client_secret.json
     ```

---

## 🧪 Kiểm tra kết nối & Khởi chạy

### 1. Kiểm tra toàn bộ kết nối
Trước khi bật Bot, hãy chạy công cụ chẩn đoán để kiểm tra cả 7 thành phần:
```bash
source .venv/bin/activate
python scripts/test_connections.py
```
Khi cấu hình đầy đủ, bảng tổng kết sẽ báo **`[PASS]`** cho:
- `SQLite DB` (`agent.db` đủ 5 bảng + `checkpoints.db` + `FERNET_MASTER_KEY`)
- `FFmpeg / FFprobe`
- `Discord Bot Token`
- `LLM (GEMINI / OPENAI)`
- `Edge-TTS (.mp3)`
- `Stock API (PIXABAY / PEXELS)`
- `Google OAuth (YT+Drive)` _(sẽ chuyển sang `[PASS]` ngay sau khi bạn chạy `/channel-add` lần đầu trên Discord)_

### 2. Khởi chạy hệ thống
```bash
source .venv/bin/activate
python run.py
```

---

## 💬 Bảng tra cứu 13 lệnh Discord Slash Commands

| Lệnh | Cú pháp & Tham số | Chức năng |
| :--- | :--- | :--- |
| **`/check-apis`** | `/check-apis` | Chẩn đoán trực tiếp thời gian thực mọi API (SQLite, Gemini, Pixabay, Edge-TTS, Google Drive, YouTube & Quota) kèm mã HTTP và độ trễ `ms`. |
| **`/ping`** | `/ping` | Kiểm tra độ trễ Discord, trạng thái SQLite, `checkpoints.db`, tiến trình nền `AsyncIOScheduler` và thư mục tạm. |
| **`/channel-add`** | `/channel-add [niche] [default_format]` | Tạo link đăng nhập Google OAuth. Mở link trên trình duyệt của chính điện thoại đang chạy Termux để liên kết kênh YouTube + Google Drive. |
| **`/channel-list`** | `/channel-list` | Xem danh sách các kênh YouTube đã kết nối, số subscribers/videos, ID thư mục Drive và chính sách lịch ưu tiên. |
| **`/sync-yt`** | `/sync-yt [channel]` | Đồng bộ tên kênh, số sub, danh sách 30 video gần nhất, lượt xem, thời lượng và lịch hẹn giờ từ YouTube về bảng `youtube_videos`. |
| **`/suggest-ideas`** | `/suggest-ideas [count] [focus]` | AI phân tích 50 video đã đăng để gợi ý `1–4` ý tưởng mới không trùng lặp, kèm nút **`🎬 Tạo #1`–`#4`** và nút **`🔄 Tạo lại (Regenerate)`**. |
| **`/make-vid`** | `/make-vid topic [format] [notes]` | **Bước 1:** Tạo Thread riêng, chạy pipeline 5 bước + Auto QA, gửi trực tiếp file `.mp4` vào Thread kèm 3 nút: **Phê duyệt & Tải lên Drive**, **Yêu cầu sửa**, **Hủy bỏ**. |
| **`/schedule-vid`** | `/schedule-vid job_id publish_at [title] [description]` | **Bước 2:** Đẩy video đã `APPROVED` lên YouTube ở chế độ hẹn giờ (`YYYY-MM-DD HH:MM` hoặc gõ `auto` để tự chọn khung giờ trống hợp lệ). |
| **`/schedule-setup`** | `/schedule-setup channel preferred_days preferred_hours min_gap` | Cấu hình lịch đăng ưu tiên cho kênh (ví dụ: `channel:default`, `preferred_days:MON,WED,FRI`, `preferred_hours:19:00,20:30`, `min_gap:18`). |
| **`/schedule-list`** | `/schedule-list` | Xem danh sách các video đã hẹn giờ xuất bản trên YouTube cùng 3 khung giờ trống gợi ý tiếp theo. |
| **`/job-status`** | `/job-status [job_id]` | Xem trạng thái chi tiết, thông số Auto QA (`LUFS`, thời lượng), số lần sửa đổi, link thư mục Google Drive và lịch sử audit của job. |
| **`/cancel-job`** | `/cancel-job job_id` | Hủy bỏ một job chưa xuất bản và xóa sạch thư mục nháp trong `/sdcard/YT_Agent/tmp/` để giải phóng bộ nhớ máy. |
| **`/quota-status`** | `/quota-status` | Theo dõi biểu đồ hạn mức YouTube Data API v3 đã dùng trong ngày so với ngưỡng an toàn **Quota Guard (9,000 units)** và số lượt tải video còn lại. |

---

## 🛡️ Lưu ý bảo mật & Vận hành

- **Tuyệt đối không commit khóa bí mật:** Tệp `.gitignore` đã được cấu hình sẵn để chặn `.env`, `.venv/` và toàn bộ dữ liệu nhạy cảm trong `data/*` (`agent.db`, `checkpoints.db`, `client_secret.json`).
- **Chạy nền ổn định trên Android:** Khi sử dụng Termux trên điện thoại, hãy tắt tối ưu hóa pin (_Battery Optimization -> Unrestricted_) cho ứng dụng **Termux** để hệ điều hành Android không tự đóng tiến trình nền khi tắt màn hình.
