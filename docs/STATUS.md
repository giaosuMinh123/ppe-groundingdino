# Project Status

Cập nhật: 2026-11-29

## Roadmap (roadmap 8 stage gốc)
| Stage | Nội dung | Trạng thái | Nguồn |
|---|---|---|---|
| 1 | Repository protection and branch creation | Hoàn thành, **còn chờ final secret check** | Owner |
| 2 | Claude Project setup | Gần hoàn thành; phần còn lại: UNKNOWN | Owner |
| 3 | Repository audit (AUDIT 01–03, Priority Audit) | Hoàn thành | Owner |
| 4 | Project documentation | **Đang làm:** 8 file đã có trên branch tài liệu; đang chỉnh sửa | Owner; Git |
| 5 | Hoàn thiện và đồng bộ tài liệu | Đang làm: task đồng bộ sau khi xóa 3 file | Owner, 2026-11-29 |
| 6 | UNKNOWN (tên chưa được cung cấp) | Chưa bắt đầu | Owner |
| 7 | UNKNOWN (tên chưa được cung cấp) | Chưa bắt đầu | Owner |
| 8 | UNKNOWN (tên chưa được cung cấp) | Chưa bắt đầu | Owner |

## Repository (kiểm tra ngày 2026-11-29)
| Branch | Commit tại lần kiểm tra |
|---|---|
| `main` | `334088e0798a791b9a0c62df09218334fc26c3fa` |
| `project-documentation-init` | `c5106873f49e43377b278f81818c72bfd8cb8d59` |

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

### File đã xóa trên `project-documentation-init`
| File | Commit xóa |
|---|---|
| `demo/grounding_dino_ppe_optimized.py` | `f916e29` |
| `demo/inference_on_a_image_3.py` | `9da03de` |
| `demo/classes_5.txt` | `c510687` |

Số file: 83 tại `334088e`; 92 tại `16810a2`; 89 tại `c510687`. Tại lần kiểm tra
2026-11-29, `main` vẫn ở `334088e`.

P1 đang thiếu script inference cũ (xem `CODEBASE_MAP.md`, mục 4).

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
- [ ] Owner quyết định trạng thái P1 và script thay thế, nếu cần.
- [ ] Tên file đã xóa còn trong docstring của `OLD`, `NEW`, `EVAL` và help của
      `batch_infer_and_compare.py`. Sửa source cần task được duyệt riêng.

Stage 6–8 chưa bắt đầu.

## Handoff
- **Đã làm:** audit; 8 file tài liệu và `yolosync` đã có trên `project-documentation-init`.
  Ngày 2026-11-29: đồng bộ tài liệu sau khi 3 file bị xóa; không sửa source.
- **Quyết định mới:** không có trong task đồng bộ. Quyết định gần nhất: DEC-09.
- **Chưa hoàn tất:** secret check; đưa lên `main`. Việc đóng Stage 4: chưa được ghi nhận.
- **Câu hỏi mở:** Q-02 đến Q-05 trong `DECISIONS.md`; trạng thái P1 và script thay thế.
- **Bước kế tiếp:** owner review diff, sau đó quyết định commit, push, merge.
