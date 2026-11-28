# Project Status

Cập nhật: 2026-11-28

## Roadmap
| Stage | Nội dung | Trạng thái | Nguồn |
|---|---|---|---|
| 1 | Repository protection and branch creation | Hoàn thành, **còn chờ final secret check** | Owner; branch đã xác minh |
| 2 | Claude Project setup | Gần hoàn thành | Owner; phần còn lại: UNKNOWN |
| 3 | Repository audit (AUDIT 01–03, Priority Audit) | Hoàn thành | Owner |
| 4 | Project documentation | **Đang làm: chờ duyệt bản nháp** | Owner |
| 5–8 | Tên và nội dung chưa được ghi ở đây | Chưa bắt đầu | Owner |

## Repository
- `main` và `project-documentation-init` cùng trỏ `334088e` khi kiểm tra gần nhất
  trong ngày 2026-11-28.
- Snapshot này chưa có `CLAUDE.md` hay `docs/`.
- `NEW` chưa có trong repo.
- Các số dòng trong tài liệu gắn với `334088e`, kể cả khi `HEAD` đổi sau này.

## Claude Project sync
- Source: GitHub, branch `main`, có bộ lọc.
- Bộ lọc hiện không gồm `/CLAUDE.md` và `/docs/`.

## Ghi chú về audit
- Priority Audit: tham chiếu hiện hành.
- Audit 03 chỉ áp dụng cho `OLD` và `EVAL`; đợt Audit 03 cho `NEW` bị dừng, chưa hoàn thành.
- Mọi audit là đọc tĩnh. Không chạy inference, evaluation, benchmark hay build.

## Việc đang chờ
- [ ] Owner duyệt 8 bản nháp.
- [ ] Final secret check (Stage 1). Chưa được ghi nhận là đã thực hiện.
- [ ] Sau khi duyệt: đưa tài liệu vào repo theo cách owner chọn.
- [ ] Để Claude Project đọc được: tài liệu phải có trên `main`, và owner thêm
      `/CLAUDE.md`, `/docs/` vào bộ lọc sync, rồi kiểm tra lại.
- [ ] Owner xác nhận các thông tin `STATED` trong `PROJECT_OVERVIEW.md`.

Không bắt đầu Stage 5 khi chưa có phê duyệt.

## Handoff
- **Đã làm:** audit; soạn bản nháp tài liệu Stage 4.
- **Chưa làm:** ghi tài liệu vào repo, commit, push; secret check.
- **Câu hỏi mở:** Q-01 đến Q-05 trong `DECISIONS.md`.
- **Bước kế tiếp:** chờ owner review.
