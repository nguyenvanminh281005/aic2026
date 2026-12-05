PROJECT RULES & CODING CONVENTIONS

Peakleball System (Visual Information Retrieval)

📌 Mục tiêu dự án:
Xây dựng hệ thống truy vấn đa phương tiện (Video/Image Retrieval) với kiến trúc Clean Code, Modular, Reusable và tối ưu hiệu suất.

1. Tech Stack & Core Rules

1.1. Core Technologies (Bắt buộc)

Framework: Next.js 13+ (App Router).

Language: TypeScript (Strict mode).

Styling: TailwindCSS.

Icons: lucide-react.

Data Fetching: swr hoặc tanstack-query (nếu cần client-side fetching), hoặc native fetch trong Server Components.

Backend/API related code phải tuân thủ thêm:
- `.github/fastapi-rules.md` cho FastAPI và AI pipeline.
- `.github/milvus_rules.md` cho Milvus/vector search.
- `.github/video-serving-rules.md` cho thumbnail, video URL, modal playback và static media serving.

1.2. Server vs Client Components

Ưu tiên tối đa Server Components (RSC) để tối ưu SEO và performance.

Chỉ sử dụng "use client" khi thực sự cần thiết:

Sử dụng React Hooks (useState, useEffect, useRef...).

Xử lý tương tác người dùng (onClick, onChange, onSubmit).

Sử dụng Browser API (window, document, localStorage).

Xử lý Drag & Drop hoặc Paste Image.

2. Quy tắc về Component

2.1. Nguyên tắc thiết kế

Atomic Design: Chia nhỏ UI thành các thành phần nhỏ nhất có thể.

Single Responsibility: Mỗi component chỉ làm 1 việc duy nhất.

Composition: Ưu tiên children prop để lồng ghép component thay vì prop drilling.

Tái sử dụng: Không hardcode nội dung, sử dụng props để truyền dữ liệu.

2.2. Các Component REQUIRED (Phải có)

Copilot/Developer cần xây dựng hoặc tái sử dụng các component sau trong components/:

A. Base Components (components/ui/)

Button: Các biến thể (primary, secondary, ghost, outline).

TextInput: Input text có hỗ trợ label và error message.

Modal: Dialog hiển thị chi tiết hoặc settings.

Card: Container có border, shadow chuẩn cho các item.

LoadingSpinner: Hiển thị trạng thái chờ.

B. Feature Components (components/search/ hoặc components/features/)

SearchQueryBox: Input chính để nhập câu truy vấn (Text-to-Video).

ImageUploadArea: Khu vực kéo thả hoặc paste ảnh để search (Image-to-Video).

VideoPlayer: Component hiển thị video preview, hỗ trợ seek đến timestamp.

SearchResult: Grid hoặc List hiển thị kết quả trả về.

FilterPanel: Chứa các input lọc nâng cao (OCR, ASR, Object).

C. Video Serving Components (Bắt buộc cho search result)

ThumbnailGrid/Card: Hiển thị kết quả bằng thumbnail, không dùng nhiều `<video>`.

VideoPreviewModal: Modal/detail panel chỉ chứa 1 video active, seek đến `startTime`.

MediaUrl helpers: Hàm build/validate `thumbnailUrl` và `videoUrl` từ API response nếu cần, không ghép local filesystem path trong UI.

3. Cấu trúc Thư mục (Folder Structure)

Dự án phải tuân thủ cấu trúc sau:

src/
├── app/                 # Chỉ chứa route logic (page.tsx, layout.tsx)
├── components/          # Mọi UI component nằm ở đây
│   ├── ui/              # Các component cơ bản (Button, Input...)
│   ├── search/          # Các component đặc thù cho trang Search
│   └── layout/          # Header, Sidebar, Footer
├── lib/                 # Logic xử lý, utils, API calls (KHÔNG chứa UI)
├── hooks/               # Custom React Hooks
├── types/               # TypeScript interfaces/types
└── styles/              # Global styles


Quy tắc quan trọng:

Không được bỏ component definition vào thư mục app/.

app/ chỉ dùng để import component và bố cục trang.

Logic xử lý dữ liệu phức tạp phải tách ra file riêng trong lib/.

4. Quản lý State & Logic

Tách biệt Logic và UI:

UI Component chỉ nhận props và hiển thị.

Logic (call API, transform data) nên nằm trong Custom Hooks hoặc lib/.

Validation: Sử dụng zod để validate form data hoặc API response.

Types: Mọi data flow đều phải có Type/Interface rõ ràng trong types/.

5. Quy tắc về Style (TailwindCSS)

Không tạo file CSS riêng (trừ globals.css).

Mobile-first: Style mặc định cho mobile, dùng md:, lg: cho desktop.

Class Ordering: Sắp xếp class theo thứ tự logic (Layout -> Box Model -> Typography -> Visual).

Ví dụ: flex justify-center p-4 text-lg font-bold text-white bg-blue-500 rounded-md

Consistency:

Dùng gap-x, p-y thống nhất.

Shadow và Rounded phải đồng bộ toàn project.

6. Naming Conventions

Components: PascalCase (VD: SearchBox.tsx, VideoItem.tsx).

Files/Utils: camelCase (VD: apiClient.ts, formatDate.ts).

Folders: kebab-case hoặc camelCase (thống nhất 1 kiểu).

Types: Prefix I hoặc T là tùy chọn, nhưng tên phải mô tả danh từ (VD: VideoResult, SearchQuery).

7. Quy định trang Search (/search)

Trang tìm kiếm là trọng tâm, phải được chia layout rõ ràng:

7.1. Sidebar / Filter Area (Left or Top)

Phải bao gồm các component điều khiển input:

<SearchQueryBox />: Input chính.

<ImageUploadArea />: Để upload ảnh query.

Advanced Filters:

<TextInput label="OCR" />: Lọc theo text xuất hiện trong video.

<TextInput label="ASR" />: Lọc theo lời thoại/âm thanh.

<TextInput label="Objects" />: Lọc theo vật thể (nếu có).

7.2. Main Content Area

<SearchResult />:

Trạng thái Loading: Skeleton loader.

Trạng thái Empty: "No results found".

Trạng thái Có dữ liệu: Grid các Video Card.

Video preview requirements:

Grid chỉ render thumbnail image.

Click result mới mở video modal/detail panel.

Modal chỉ có một `<video>` active và seek theo timestamp từ API.

Không autoplay nhiều video hoặc preload toàn bộ video trong danh sách.

Layout Requirements:

Phải sử dụng toàn bộ không gian trang (full width/height).

KHÔNG được chỉ justify-center content ở giữa màn hình.

Sử dụng min-h-screen hoặc h-full để tận dụng chiều cao.

Grid/List phải responsive và fill toàn bộ container.


8. Code Quality & Best Practices

No Inline Functions: Tránh viết onClick={() => { ...logic dài dòng... }}. Hãy tách ra const handleAction = ....

DRY (Don't Repeat Yourself): Nếu một đoạn code lặp lại 2 lần, hãy tách thành function hoặc component.

Strict Typing:

❌ KHÔNG dùng any.

✅ Định nghĩa type rõ ràng cho props, state, và API response.

Clean Imports:

Sử dụng Absolute Imports (nếu đã cấu hình tsconfig): @/components/... thay vì ../../components/....

9. Giới hạn (Constraints)

Copilot KHÔNG ĐƯỢC:

Tạo component quá lớn (> 100 dòng). Nếu lớn hơn, phải tách sub-component.

Nhét logic xử lý (fetch, filter algorithm) vào ngay trong JSX return.

Tự ý cài thêm thư viện npm mới nếu không được yêu cầu.

Sử dụng CSS Modules hoặc Styled Components (chỉ dùng Tailwind).

Viết JSX lồng nhau quá 3 cấp (Callback hell trong UI). Hãy tách component.

Render nhiều `<video>` trong grid search result.

Fetch video MP4 thành blob chỉ để phát preview thông thường.

Hiển thị hoặc ghép absolute local path như `/mnt/data/...` trong frontend.

10. Checklist Kiểm tra (Trước khi commit code)

[ ] Code đã được định dạng (Prettier/ESLint)?

[ ] Không còn console.log debug?

[ ] Các biến và hàm đã được đặt tên có nghĩa?

[ ] UI có responsive trên mobile không?

[ ] Component có tái sử dụng được không?