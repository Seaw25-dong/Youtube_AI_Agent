# 🎬 YouTube Video Automation Agent (Mobile-Lite v1.2)

Hệ thống tự động hóa khép kín quy trình nghiên cứu ngách, sáng tạo kịch bản nhiều tập, kiểm duyệt chính sách kiếm tiền YPP, dựng video **Full HD `1080p`** (**Shorts `9:16`** & **Long-form `16:9` dài `7–15 phút`**), duyệt nháp song ngữ và hẹn giờ xuất bản YouTube (**Thủ công & Autopilot 24–48h**) chạy trực tiếp trên điện thoại **Android (Termux / PRoot-Distro ARM64)** qua trung tâm điều hành **Discord Studio Mission Control**.

Vận hành theo kiến trúc **Single-Process Asyncio** siêu nhẹ: toàn bộ Discord Bot (35 lệnh slash + 10 kênh chuyên biệt), máy chủ Google OAuth `localhost:8080`, máy chủ xem trước HD HTTP Range `localhost:8081`, pipeline dựng phim phân mảnh LangGraph + FFmpeg và các bộ lập lịch `APScheduler` chạy thống nhất trong **một tiến trình Python duy nhất** — `$0` hạ tầng đám mây, không cần Docker, PostgreSQL, Redis, S3 hay OpenCV/Matplotlib.

---

## ✨ Điểm mới & Tính năng cốt lõi (v1.2)

### 1. Xưởng Dựng Phim Full HD `1080p` Chống Tràn RAM (`src/video_pipeline.py`)
- **Full HD sắc nét trên ARM64:** Xuất bản `1080x1920 @ 30fps` cho **SHORTS** và `1920x1080 @ 24fps` cho **LONG_FORM (`7–15 phút`)** với thuật toán phóng ảnh `Lanczos + unsharp` + overscan gọn nhẹ (`1.125x`), dựng cuốn chiếu từng cảnh (`scene_XXX.mp4`) rồi nối stream-copy (`-c copy`) không tốn RAM và không tái mã hóa lần 2.
- **Đồng bộ khung hình A/V & Phụ đề điện ảnh 1 lượt:** Khớp chính xác thời lượng PCM WAV từng cảnh với bội số khung hình `24fps`/`30fps` (độ lệch A/V `< 0.08s`), đóng phụ đề `.ass` 1080p ngay trong cùng lượt mã hóa cảnh và xuất kèm `subtitles.srt` + `contact_sheet.jpg` + `thumbnail.jpg` chuẩn HD.
- **Xem trước HD tức thì (`localhost:8081`):** Với video vượt ngưỡng đính kèm `9.5 MB` của Discord, máy chủ nội bộ `src/preview_server.py` hỗ trợ **HTTP Range (`206 Partial Content`)** giúp tua/xem nét Full HD ngay trên trình duyệt điện thoại mà không tốn 4G hay dung lượng Google Drive trước khi duyệt.

### 2. Chống Lỗi `429 / 402` Đa Tầng & Kiểm Định Thị Giác Sắc Nét (`src/integrations/`)
- **Chuỗi nhà cung cấp ảnh AI tự chuyển mạch (`IMAGE_PROVIDER_ORDER`):** `Cloudflare Workers AI (FLUX.1 schnell)` ➔ `fal.ai` ➔ `Pollinations (tự động giãn nhịp 16.5s chống 402)` ➔ `Pixabay / Pexels` ➔ `Tái phối màu thông minh (reused_ai)` — cam kết **0 màn hình màu trơn**.
- **Cổng kiểm tra độ nét Pillow (`IMAGE_MIN_SHARPNESS`) & Tỷ lệ hình ảnh Kinh Thánh (`>= 50%`):** Tự động lọc bỏ ảnh mờ nhòe / lỗi giải phẫu bàn tay / màu sắc kinh dị ngay bằng `PIL.ImageFilter.FIND_EDGES` và đảm bảo tối thiểu 50% phân cảnh (cùng Cảnh 1 & Thumbnail) thể hiện hình ảnh trang trọng, giàu ánh sáng cổ điển về Chúa Jesus, Thập Tự Giá và Kinh Thánh.
- **Edge-TTS bền bỉ trên sóng 4G:** Tự động chia câu cho cảnh dài, giãn nhịp giữa các cảnh, thử lại exponential backoff khi gặp lỗi WebSocket `1006` và chuyển sang chuỗi giọng đọc dự phòng cùng ngôn ngữ.

### 3. Giao Diện Duyệt Song Ngữ `English (Tiếng Việt)` & Khóa Cứng `100% English` Khi Lên YouTube
- Trên Discord: Mọi ý tưởng, thẻ duyệt nháp, kho đã duyệt và lịch công chiếu đều hiển thị tiêu đề song ngữ cùng bản tóm tắt nội dung tiếng Việt (`title_vi`, `overview_vi`, `outline_vi`).
- Trên Video & YouTube (`STRICT_ENGLISH_ONLY=true`): Hai chốt chặn ký tự tiếng Việt (trước khi thu giọng TTS và ngay trước khi gọi `videos().insert()`) đảm bảo **100% giọng đọc, phụ đề, tiêu đề, mô tả, tags và dấu thời gian chương trên YouTube là tiếng Anh chuẩn bản xứ**.

### 4. Cổng Kiểm Duyệt YPP & Chống "Vàng Tiền" Trước Xuất Bản (`src/policy_guard.py`)
- Tự động quét tại **2 chốt bắt buộc** (`pre_render` trước khi chạy TTS/ảnh AI để không lãng phí CPU/4G, và `pre_upload` trước khi đẩy lên YouTube):
  1. Tuyên bố chữa khỏi bệnh y khoa / khuyên bỏ thuốc điều trị (*Misinformation*).
  2. Mô tả máu me / bạo lực chi tiết trong cả lời thoại lẫn prompt ảnh dễ bị giới hạn quảng cáo (*"vàng tiền"*).
  3. Câu tương tác ép buộc mê tín (*"bỏ qua sẽ xui xẻo"*, hứa làm giàu cấp tốc).
  4. Độ tương đồng tiêu đề & câu mở đầu `>= 78%` so với 15 video gần nhất (*Repetitious/Reused Content*).
- Tự động viết lại các điểm nhạy cảm mức vừa sang văn phong Kinh Thánh trang trọng (`🟡 Đã tự động làm sạch`), chặn triệt để vi phạm nghiêm trọng (`🔴 Bị chặn`), tự bật nhãn công bố AI (`containsSyntheticMedia = True`) và gắn huy hiệu `🛡️ Kiểm duyệt YPP` trên mọi thẻ duyệt.

### 5. Động Cơ Chuỗi Video Nhiều Tập (`src/series_engine.py`) & Autopilot Vùng Đệm `24–48h` (`src/autopilot.py`)
- **Multi-Episode Series (`2–14 tập`):** Thiết kế trọn bộ lộ trình Kinh Thánh cho `LONG_FORM` hoặc `SHORTS`, chuẩn hóa đánh số `Day N/Total:` / `Part N/Total:`, tự nối câu mở đầu nhắc lại Tập `N-1`, gieo cầu nối sang Tập `N+1`, tự gắn link `Watch Previous Episode: https://youtu.be/...` vào mô tả YouTube và báo cáo hoàn thành chuỗi tại `#💡│y-tuong-moi`.
- **Autopilot Tự Hành (Mặc định `TẮT`, bật/tắt 1 chạm):** Tự động duy trì vùng đệm lịch đăng **24–48 giờ** trên YouTube theo giờ Việt Nam (`2 Shorts/ngày` lúc `07:00` & `19:00` + `1 Long-form 8–13 phút/2 ngày` lúc `21:00`), ưu tiên nối tiếp tập kế của Series đang bật, chấm điểm ý tưởng qua **AI Critic**, vượt qua **6 tiêu chí Auto-QA nghiêm ngặt**, nhường khóa `Semaphore(1)` cho lệnh thủ công, bảo vệ pin (`< 25%`), tự ngắt cầu dao khi lỗi liên tiếp và cho phép xem trực tiếp từng cảnh qua `/autopilot-progress`.

### 6. Hệ Sinh Thái Tăng Trưởng & Tình Báo Ngách (`$0` / Tiết Kiệm Quota Tối Đa)
- **Watchlist RSS (`0` YouTube API Quota — `src/watchlist.py`):** Ghim tối đa 5 kênh đối thủ, tự quét Atom RSS mỗi 2 giờ, phân tích điểm hút view bằng tiếng Việt và tạo ý tưởng đối trọng 1 chạm.
- **Radar Soi 5 Video Đối Thủ Cùng Tag (`src/competitor_spy.py`):** Tự động dò 5 video mới đăng (`<= 72h`) trùng bộ tag kênh mỗi ngày lúc `10:30` VN (`~102 units`) — không cần dán link thủ công.
- **Radar Ngách Trending (`src/trend_watcher.py`):** Kết hợp YouTube Autocomplete & Google Trends RSS (`0 quota`) với chấm điểm Outlier có trần bảo vệ quota (`<= 400 units`), chạy định kỳ Thứ 2 & Thứ 5 lúc `09:00` VN.
- **Theo Dõi Tiến Độ Bật Kiếm Tiền YPP, Biểu Đồ Tăng Trưởng Pillow & Cảnh Báo Cắn Đề Xuất (`src/ypp_tracker.py`, `src/growth_charts.py`):** Đo lường trực tiếp Mốc 1 (`500 Sub`) & Mốc 2 (`1,000 Sub`), vẽ biểu đồ PNG Dark-Mode 7 ngày / 30 ngày bằng `Pillow` thuần, và tự cảnh báo mỗi 3 giờ khi có video mới vượt `>= 2.5x` trung bình kênh kèm nút tạo Bình luận ghim & Phần 2 đón sóng.
- **Theo Dõi Chính Sách YouTube Chính Thức (`src/policy_watcher.py`):** Quét RSS YouTube Official Blog, Creator Insider, YouTube Creators & trang Help Center mỗi ngày lúc `08:00` VN, lọc tin YPP/AI và tóm tắt tác động cho kênh Faceless bằng tiếng Việt tại `#📜│chinh-sach-yt`.

---

## 🗺️ Sơ Đồ Kiến Trúc & Luồng Sản Xuất v1.2

```mermaid
flowchart TD
    subgraph Studio["Discord Studio Mission Control (10 Kênh Chuyên Biệt & 35 Slash Commands)"]
        IDEA["#💡│y-tuong-moi: /suggest-ideas & /series-create"]
        RADAR["#🔥│ngach-trending & #🕵️│soi-doi-thu (Tag-Radar + RSS Watchlist 0-Quota)"]
        AUTO["#📌│bang-dieu-khien: Autopilot 24-48h Buffer + /autopilot-progress"]
    end

    RADAR --> IDEA
    IDEA --> PIPE
    AUTO --> PIPE

    subgraph PIPE["VideoPipeline Full HD 1080p (Semaphore(1) + Termux Wake-Lock)"]
        S1["Stage 1: Two-Step Storyboard + Series Continuity + Tóm tắt VI"]
        PG1["🛡️ Pre-Publish Policy Guard (pre_render: Chống Vàng Tiền & Trùng Lặp >=78%)"]
        EN1["🌐 Hard Pure-English Gate (0 ký tự tiếng Việt trong lời bình/phụ đề)"]
        S2["Stage 2: Edge-TTS Chống Đứt Mạng 4G + Khớp Khung Hình PCM + .srt/.ass"]
        S3["Stage 3: Multi-Provider AI Images (CF -> fal -> Pollinations -> Stock) + Pillow Sharpness"]
        S4["Stage 4: Chunked 1080p FFmpeg Render + -20dB Ducking + -14 LUFS + Thumbnail/Contact Sheet"]
        S5["Stage 5: Auto QA (ffprobe 1080p, LUFS, A/V Sync <= 0.15s, 6-Point Autopilot QA)"]
        S1 --> PG1 --> EN1 --> S2 --> S3 --> S4 --> S5
    end

    S5 -- "Manual Mode" --> PREVIEW["#🎞️│san-xuat-video Thread + Stream HD http://127.0.0.1:8081"]
    PREVIEW -- "✓ Phê duyệt" --> DRIVE["Google Drive Backup (#✅│kho-da-duyet + 9 Tag Giờ Nhanh 07h..23h)"]
    DRIVE --> SCHED["#🗓️│lich-cong-chieu: Pre-Upload Policy Guard + Pure-English YouTube Upload"]
    S5 -- "Autopilot 6/6 PASS" --> SCHED
```

---

## 🏛️ Cấu Trúc 10 Kênh Discord Studio (`/setup-studio`)

Chỉ cần gõ **`/setup-studio`** một lần duy nhất, Bot sẽ tự động khởi tạo danh mục, phân quyền màu vai trò (`👑 Studio Owner`, `🤖 AI Producer`), ghim bảng nút điều khiển cố định (`Persistent Views`) cho từng kênh và kích hoạt **Bộ lọc phân luồng lệnh theo kênh** (gõ `/lenh` ở bất kỳ đâu để xem trợ giúp đúng ngữ cảnh):

| Danh mục | Kênh Discord | Vai trò & Bảng nút thao tác nhanh 1 chạm |
| :--- | :--- | :--- |
| **🎛️ ĐIỀU KHIỂN** | `📌│bang-dieu-khien` | Bảng điều khiển trung tâm 11 nút, bật/tắt Autopilot, quản lý kênh YouTube OAuth. |
| | `💡│y-tuong-moi` | Gợi ý ý tưởng (`Hỗn hợp` / `Shorts` / `Long-form`) & quản lý **Chuỗi nhiều tập (Series)**. |
| | `🔥│ngach-trending` | Radar săn ngách con Chúa Jesus bứt phá view (Outlier) & ngách Faceless quốc tế. |
| | `🕵️│soi-doi-thu` | Soi 5 video đối thủ mới đăng cùng tag + theo dõi **Watchlist RSS (tối đa 5 kênh, 0 quota)**. |
| | `🩺│trang-thai-api` | Kiểm tra `/check-apis`, hạn mức `/quota-status`, tiến độ & cầu dao an toàn Autopilot. |
| **🎬 XƯỞNG DỰNG PHIM** | `🎞️│san-xuat-video` | Nút `🎬 Tạo video mới` (Modal) & `/make-vid` — mỗi video mở 1 Thread riêng kèm link HD `8081`. |
| | `✅│kho-da-duyet` | Lưu trữ lịch sử video đã duyệt lên Google Drive kèm bảng 9 nút hẹn giờ nhanh (`07h..23h`). |
| **📅 XUẤT BẢN YOUTUBE** | `🗓️│lich-cong-chieu` | Lịch hẹn giờ công chiếu hợp nhất (`🤖 AUTO` & `✋ TAY`) hiển thị chuẩn Giờ Việt Nam + đếm ngược. |
| | `📊│thong-ke-kenh` | Báo cáo `/sync-yt`, tiến độ kiếm tiền **YPP**, biểu đồ PNG `7d/30d` & cảnh báo **Cắn đề xuất**. |
| | `📜│chinh-sach-yt` | Tin chính sách kiếm tiền/AI chính thức từ YouTube & công cụ `/policy-check` chống vàng tiền. |

---

## 📂 Cấu Trúc Thư Mục Dự Án

```text
yt-agent-mobile/
├── .env.example                # Mẫu cấu hình đầy đủ biến môi trường v1.2
├── .gitignore                  # Loại trừ .env, .venv/, data/*, work/, file media tạm
├── README.md                   # Tài liệu tổng quan, kiến trúc & tra cứu nhanh 35 lệnh
├── requirements.txt            # Thư viện Python nhẹ, tương thích gốc ARM64 / Termux
├── run.py                      # Điểm khởi chạy hợp nhất (Bot + Preview Server 8081 + Schedulers)
├── data/                       # Lưu agent.db (18 bảng WAL), checkpoints.db, client_secret.json
├── docs/
│   └── YT_Agent_Mobile_Lite_Documentation.txt  # Tài liệu kỹ thuật, DDL 18 bảng & SOP vận hành
├── scripts/
│   ├── setup_termux.sh         # Cài đặt gói Termux/PRoot, tạo /sdcard/YT_Agent/tmp & .venv
│   └── test_connections.py     # Kiểm tra kết nối tự động toàn bộ hạ tầng ([PASS]/[FAIL])
└── src/
    ├── __init__.py             # Phiên bản gói (v1.2.0)
    ├── config.py               # Cấu hình Pydantic Settings v1.2
    ├── db.py                   # Lớp SQLite WAL bất đồng bộ (18 bảng + tự động migrate an toàn)
    ├── security.py             # Mã hóa đối xứng Fernet cho Google OAuth credentials
    ├── api_diagnostics.py      # Bắt lỗi API tường minh (HTTP code, file:line, JSON) & /check-apis
    ├── preview_server.py       # Máy chủ HTTP Range (127.0.0.1:8081) xem trước MP4 Full HD
    ├── studio_utils.py         # Lưu đồ kênh Studio (studio_layout.json) & tạo icon Pillow
    ├── slot_calculator.py      # Tính khung giờ trống & kiểm tra khoảng cách lịch đăng
    ├── video_pipeline.py       # Pipeline dựng video 1080p 5 giai đoạn (LangGraph + FFmpeg)
    ├── autopilot.py            # Động cơ Autopilot 24–48h, AI Critic, 6-Point QA & Progress Tracker
    ├── policy_guard.py         # Cổng kiểm duyệt YPP & chống vàng tiền trước render và trước upload
    ├── series_engine.py        # Động cơ chuỗi nhiều tập (2–14 tập), nối mạch recap & link YouTube
    ├── watchlist.py            # Theo dõi tối đa 5 kênh đối thủ qua Atom RSS (0 YouTube API quota)
    ├── competitor_spy.py       # Tự động soi 5 video đối thủ mới đăng cùng bộ tag kênh
    ├── trend_watcher.py        # Radar ngách Trending (Autocomplete + Trends RSS + Outlier Score)
    ├── growth_charts.py        # Vẽ biểu đồ PNG Dark-Mode bằng Pillow & Cảnh báo cắn đề xuất
    ├── ypp_tracker.py          # Đo tiến độ bật kiếm tiền YPP (500 Sub / 1,000 Sub) & vận tốc ngày
    ├── policy_watcher.py       # Theo dõi RSS Blog/Kênh chính thức của YouTube & Help Center
    ├── scheduler.py            # Xác minh video hẹn giờ lên PUBLIC, sync định kỳ & dọn file tạm
    ├── bot.py                  # Trung tâm Discord Studio (35 lệnh slash, Scope Guard, Persistent Views)
    └── integrations/
        ├── retry_utils.py      # Bộ điều phối chống lỗi 429/402, đọc Retry-After & exponential jitter
        ├── google_oauth.py     # Máy chủ OAuth 2.0 cục bộ (localhost:8080/oauth/callback)
        ├── youtube_client.py   # YouTube Data API v3 (sync, YPP 90d, Pure-English resumable upload)
        ├── gdrive_client.py    # Google Drive API v3 (sao lưu video.mp4, thumbnail, .srt, storyboard)
        ├── llm_client.py       # Gemini / OpenAI (Two-step chaptered script, tóm tắt VI, AI Critic)
        ├── image_client.py     # Đa nhà cung cấp ảnh AI (Cloudflare -> fal -> Pollinations) + Blur Guard
        ├── tts_client.py       # Edge-TTS chống lỗi 1006 trên 4G, fallback voice chain & ElevenLabs
        └── stock_client.py     # Pixabay / Pexels HD sourcing có pacing & circuit-breaker
```

---

## 🚀 Cài Đặt & Khởi Chạy Trên Android Termux

### 1. Cấp quyền bộ nhớ & cài đặt tự động
```bash
termux-setup-storage
git clone https://github.com/Seaw25-dong/Youtube_AI_Agent.git yt-agent-mobile
cd yt-agent-mobile
chmod +x scripts/setup_termux.sh
./scripts/setup_termux.sh
```

### 2. Cấu hình khóa bí mật `.env` & Google OAuth
```bash
cp .env.example .env
chmod 600 .env
# Sinh khóa mã hóa Fernet 32-byte để dán vào FERNET_MASTER_KEY trong .env:
.venv/bin/python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```
- Đặt tệp OAuth 2.0 JSON tải từ Google Cloud Console (đã bật **YouTube Data API v3** và **Google Drive API**) vào `./data/client_secret.json` (`chmod 600 ./data/client_secret.json`).
- Điền `DISCORD_BOT_TOKEN`, `DISCORD_GUILD_ID`, `GEMINI_API_KEY`, và (tùy chọn) `CLOUDFLARE_ACCOUNT_ID` + `CLOUDFLARE_API_TOKEN` / `FAL_KEY` / `PIXABAY_API_KEY` trong `.env` (xem chú thích chi tiết trong `.env.example`).

### 3. Kiểm tra kết nối & khởi chạy tiến trình hợp nhất
```bash
source .venv/bin/activate
python scripts/test_connections.py
python run.py
```
Sau khi Bot báo `Discord Bot online`, vào server Discord và gõ **`/setup-studio`** để dựng toàn bộ không gian 10 kênh Studio chỉ trong vài giây!

---

## 💬 Bảng Tra Cứu Toàn Bộ 35 Lệnh Discord Slash Commands

*(Mọi lệnh đều tự động giới hạn đúng kênh chuyên trách để chống loãng Studio; lệnh `/lenh` và `/setup-studio` dùng được ở mọi kênh).*

### A. Kênh Điều Khiển Trung Tâm (`#📌│bang-dieu-khien`)
| Lệnh | Cú pháp | Chức năng |
| :--- | :--- | :--- |
| **`/setup-studio`** | `/setup-studio [apply_icons]` | Khởi tạo/đồng bộ 10 kênh Studio, vai trò màu và ghim toàn bộ bảng nút thao tác nhanh. |
| **`/lenh`** | `/lenh [xem_tat_ca]` | Hiển thị bảng lệnh dành riêng cho kênh đang đứng (hoặc toàn bộ danh bạ Studio). |
| **`/channel-add`** | `/channel-add [niche] [default_format]` | Mở phiên đăng nhập Google OAuth `localhost:8080` liên kết kênh YouTube + Google Drive. |
| **`/channel-list`** | `/channel-list` | Xem danh sách kênh YouTube đã kết nối, số Sub/Video, thư mục Drive và chính sách lịch. |
| **`/autopilot-toggle`** | `/autopilot-toggle` | Bật hoặc tắt chế độ Autopilot tự động lấp vùng đệm lịch đăng 24–48h. |
| **`/autopilot-status`** | `/autopilot-status` | Xem tổng quan vùng đệm 24–48h, pin điện thoại, hạn mức quota và nhật ký chạy Autopilot. |
| **`/autopilot-progress`** | `/autopilot-progress` | Xem trực tiếp giai đoạn (1–7), cảnh đang xử lý và thanh `%` của Autopilot kèm nút `🔄 Làm mới`. |
| **`/autopilot-run-now`** | `/autopilot-run-now` | Kích hoạt chạy ngay 1 chu kỳ quét và sản xuất 1 slot còn thiếu trong vùng đệm 24–48h. |

### B. Kênh Ý Tưởng & Chuỗi Nhiều Tập (`#💡│y-tuong-moi`)
| Lệnh | Cú pháp | Chức năng |
| :--- | :--- | :--- |
| **`/suggest-ideas`** | `/suggest-ideas [format] [count] [focus]` | Phân tích video thắng lợi trên kênh & đề xuất `1–4` ý tưởng song ngữ (`MIXED` / `SHORTS` / `LONG_FORM`). |
| **`/series-create`** | `/series-create chu_de [so_tap: 2-14] [dinh_dang] [auto_autopilot]` | Thiết kế chuỗi nhiều tập có mạch Kinh Thánh riêng từng tập, tự nối recap & hỗ trợ Autopilot. |
| **`/series-status`** | `/series-status` | Xem tiến độ từng tập (`⬜` / `⏳` / `✅` / `🟢`) của các chuỗi đang chạy, tạm dừng hoặc hoàn tất. |
| **`/series-next`** | `/series-next [series_id]` | Dựng ngay tập `PLANNED` kế tiếp của chuỗi kèm câu mở đầu nối tập trước & link mô tả YouTube. |
| **`/series-toggle`** | `/series-toggle series_id trang_thai` | Chuyển trạng thái chuỗi (`ACTIVE` / `PAUSED` / `AUTOPILOT_ON` / `AUTOPILOT_OFF`). |

### C. Kênh Xưởng Dựng Phim & Kho Đã Duyệt (`#🎞️│san-xuat-video`, `#✅│kho-da-duyet`)
| Lệnh | Cú pháp | Chức năng |
| :--- | :--- | :--- |
| **`/make-vid`** | `/make-vid topic [format] [target_minutes: 7-15] [notes]` | Tạo Thread riêng, chạy Policy Guard + pipeline Full HD `1080p` cục bộ & mở thẻ duyệt nháp. |
| **`/job-status`** | `/job-status [job_id]` | Tra cứu thông số QA (`LUFS`, độ phân giải, thời lượng), link xem thử `8081` & link Google Drive. |
| **`/cancel-job`** | `/cancel-job job_id` | Hủy job đang nháp và dọn sạch tệp tạm trong `/sdcard/YT_Agent/tmp/`. |

### D. Kênh Lịch Công Chiếu YouTube (`#🗓️│lich-cong-chieu`, `#✅│kho-da-duyet`)
| Lệnh | Cú pháp | Chức năng |
| :--- | :--- | :--- |
| **`/schedule-vid`** | `/schedule-vid job_id [gio_vn: 07h..23h/auto] [ngay] [publish_at]` | Hẹn giờ đăng video `APPROVED` lên YouTube với 9 tag giờ VN 1 chạm hoặc ngày giờ tùy chọn. |
| **`/schedule-list`** | `/schedule-list` | Xem danh sách hợp nhất mọi video `🤖 AUTO` & `✋ TAY` sắp lên sóng theo Giờ VN + đếm ngược. |
| **`/schedule-setup`** | `/schedule-setup channel preferred_days preferred_hours min_gap` | Cấu hình khung ngày/giờ đăng ưu tiên và khoảng cách tối thiểu `min_gap_hours`. |

### E. Kênh Thống Kê, YPP & Tăng Trưởng (`#📊│thong-ke-kenh`)
| Lệnh | Cú pháp | Chức năng |
| :--- | :--- | :--- |
| **`/sync-yt`** | `/sync-yt [channel]` | Đồng bộ số Sub, tổng lượt xem và danh sách video mới từ YouTube Data API v3 (`~3 units`). |
| **`/ypp-progress`** | `/ypp-progress` | Đo tiến độ bật kiếm tiền YPP Mốc 1 (`500 Sub`) & Mốc 2 (`1,000 Sub`), view Shorts 90d & giờ xem 365d. |
| **`/ypp-set-hours`** | `/ypp-set-hours hours` | Cập nhật nhanh số giờ xem công khai 365 ngày từ thẻ Earn trong YouTube Studio. |
| **`/growth-chart`** | `/growth-chart [khoang_thoi_gian: 7 | 30]` | Vẽ biểu đồ PNG Dark-Mode tăng trưởng Subscribers & Views trong 7 ngày hoặc 30 ngày qua. |
| **`/check-spikes`** | `/check-spikes` | Kiểm tra ngay các video mới đăng (`<= 72h`) vượt `>= 2.5x` trung bình kênh để đón sóng Phần 2. |

### F. Kênh Radar Trending & Soi Đối Thủ (`#🔥│ngach-trending`, `#🕵️│soi-doi-thu`)
| Lệnh | Cú pháp | Chức năng |
| :--- | :--- | :--- |
| **`/trending-niches`** | `/trending-niches [scope: IN_NICHE | GLOBAL | BOTH]` | Quét ngách con Chúa Jesus đang kéo view mạnh (Outlier) & ngách Faceless quốc tế kèm nút tạo ý tưởng. |
| **`/competitor-scan`** | `/competitor-scan` | Tự động soi 5 video đối thủ mới đăng cùng bộ tag kênh và gợi ý 5 góc phản công nguyên bản. |
| **`/watchlist-add`** | `/watchlist-add kenh` | Ghim kênh đối thủ (`@handle` / link / `UC...`, tối đa 5 kênh) vào bộ theo dõi Atom RSS (`0 quota`). |
| **`/watchlist-list`** | `/watchlist-list` | Xem danh sách kênh đang ghim trong Watchlist, thời điểm quét gần nhất và video mới nhất. |
| **`/watchlist-remove`** | `/watchlist-remove kenh` | Gỡ một kênh khỏi danh sách theo dõi Watchlist. |
| **`/watchlist-check`** | `/watchlist-check` | Quét ngay toàn bộ RSS feed của các kênh trong Watchlist (`0` YouTube Data API quota). |

### G. Kênh Chính Sách YouTube & Sức Khỏe Hệ Thống (`#📜│chinh-sach-yt`, `#🩺│trang-thai-api`)
| Lệnh | Cú pháp | Chức năng |
| :--- | :--- | :--- |
| **`/yt-policy-check`** | `/yt-policy-check` | Quét RSS Blog/Kênh chính thức của YouTube & Help Center, tóm tắt tin YPP/AI mới bằng tiếng Việt. |
| **`/policy-check`** | `/policy-check tieu_de [noi_dung]` | Kiểm thử trực tiếp Cổng Kiểm Duyệt YPP & Chống Vàng Tiền (`🟢` / `🟡` / `🔴` + bản viết lại an toàn). |
| **`/check-apis`** | `/check-apis` | Chẩn đoán trực tiếp toàn bộ kết nối (SQLite 18 bảng, Gemini, Image Chain, TTS, Preview 8081, Drive, YT). |
| **`/quota-status`** | `/quota-status` | Xem thanh hạn mức YouTube Data API v3 đã dùng trong ngày so với trần bảo vệ `9,000 units`. |
| **`/ping`** | `/ping` | Kiểm tra độ trễ Discord Gateway, tình trạng SQLite, `checkpoints.db` và các bộ lập lịch nền. |

---

## 🛡️ Bảo Mật & Lưu Ý Vận Hành 24/7 Trên Android

- **Không bao giờ lộ khóa mật lên Git:** `.gitignore` đã khóa cứng `.env`, `.venv/`, `work/` và toàn bộ dữ liệu nhạy cảm trong `data/*` (`agent.db`, `checkpoints.db`, `client_secret.json`, `studio_layout.json`).
- **Giữ Termux chạy nền 24/7:** Trong cài đặt Android, đặt chế độ Pin của ứng dụng **Termux** thành **Không hạn chế (Unrestricted)** và bật **Acquire Wakelock** trên thanh thông báo Termux để kết nối Discord & các lịch `APScheduler` luôn ổn định khi tắt màn hình.
