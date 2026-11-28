# Project Status

Cập nhật: 2026-11-28

## Roadmap (roadmap 8 stage gốc)
| Stage | Nội dung | Trạng thái | Nguồn |
|---|---|---|---|
| 1 | Repository protection and branch creation | Hoàn thành, **còn chờ final secret check** | Owner |
| 2 | Claude Project setup | Gần hoàn thành; phần còn lại: UNKNOWN | Owner |
| 3 | Repository audit (AUDIT 01–03, Priority Audit) | Hoàn thành | Owner |
| 4 | Project documentation | **Đang làm:** 8 file đã có trên branch tài liệu; đang chỉnh sửa | Owner; Git |
| 5 | UNKNOWN (tên chưa được cung cấp) | Chưa bắt đầu | Owner |
| 6 | UNKNOWN (tên chưa được cung cấp) | Chưa bắt đầu | Owner |
| 7 | UNKNOWN (tên chưa được cung cấp) | Chưa bắt đầu | Owner |
| 8 | UNKNOWN (tên chưa được cung cấp) | Chưa bắt đầu | Owner |

## Repository (kiểm tra ngày 2026-11-28)
| Branch | Commit tại lần kiểm tra |
|---|---|
| `main` | `334088e0798a791b9a0c62df09218334fc26c3fa` |
| `project-documentation-init` | `f16cde1c738425c1b636556f253676cf6e14e01c` |

Commit của branch tài liệu sẽ thay đổi sau các lần cập nhật tiếp theo.

File có trên `project-documentation-init`, thêm sau `334088e`:
- `CLAUDE.md`
- `docs/PROJECT_OVERVIEW.md`
- `docs/CODEBASE_MAP.md`
- `docs/UPSTREAM_BASELINE.md`
- `docs/EXPERIMENT_PROTOCOL.md`
- `docs/DECISIONS.md`
- `docs/STATUS.md`
- `docs/tasks/TASK_TEMPLATE.md`
- `demo/grounding_dino_ppe_optimized_timing_yolosync.py`
  (script inference chính thức, DEC-09; thêm ở commit `16810a2`)

Số dòng của `NEW` gắn với `16810a2`. Số dòng của `OLD` và `EVAL` gắn với `334088e`;
hai file này không đổi tại `16810a2`.

## Claude Project sync
- Source: GitHub, branch `main`, có bộ lọc.
- Tại lần kiểm tra cấu hình trong ngày 2026-11-28 (trước khi tài liệu được commit),
  bộ lọc không gồm `/CLAUDE.md`, `/docs/` hay file `yolosync`.
  Cấu hình hiện tại: cần kiểm tra lại.

## Ghi chú về audit
- Priority Audit: tham chiếu kỹ thuật hiện hành. Giới hạn của nó: xem DEC-05.
- Audit 03 chỉ áp dụng cho `OLD` và `EVAL`; đợt Audit 03 cho `NEW` bị dừng, chưa hoàn thành.
- Mọi audit là đọc tĩnh. Các audit không chạy inference, evaluation, benchmark hay build.

## Việc đang chờ
- [ ] Hoàn tất cập nhật tài liệu Stage 4.
- [ ] Final secret check (Stage 1). Chưa được ghi nhận là đã thực hiện.
- [ ] Đưa nội dung lên `main` khi owner quyết định.
- [ ] Cho Claude Project: thêm `/CLAUDE.md`, `/docs/` và
      `/demo/grounding_dino_ppe_optimized_timing_yolosync.py` vào bộ lọc sync, rồi kiểm tra.
- [ ] Owner xác nhận các thông tin `STATED` trong `PROJECT_OVERVIEW.md`.

Stage 5–8 chưa bắt đầu. Không bắt đầu Stage 5 khi chưa có phê duyệt.

## Handoff
- **Đã làm:** audit; 8 file tài liệu và `yolosync` đã có trên `project-documentation-init`.
- **Quyết định mới:** DEC-09, `yolosync` là script inference chính thức.
- **Chưa hoàn tất:** cập nhật tài liệu Stage 4; secret check; đưa lên `main`.
- **Câu hỏi mở:** Q-02 đến Q-05 trong `DECISIONS.md`.
- **Bước kế tiếp:** owner review bản cập nhật tài liệu.
