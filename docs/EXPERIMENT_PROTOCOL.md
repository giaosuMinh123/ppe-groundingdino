# Experiment Protocol

## Trạng thái: NOT YET APPROVED

Protocol đầy đủ chưa được duyệt. Mục đã được duyệt riêng: script inference (DEC-09).

File này **chỉ chứa phương pháp được owner phê duyệt rõ ràng**. Những thứ sau
không phải protocol:
- Default trong code, hoặc hành vi hiện tại của evaluator (xem `CODEBASE_MAP.md`).
- Phạm vi của một audit. Audit tập trung vào `combined` không biến nó thành mode
  chính thức, cũng không giới hạn dự án.
- Khuyến nghị và test đề xuất trong các audit.
- Yêu cầu `STATED` chưa được chốt thành protocol (xem `PROJECT_OVERVIEW.md`).

## Các mục của protocol
| Mục | Giá trị được duyệt |
|---|---|
| Câu hỏi nghiên cứu, đối tượng so sánh | UNKNOWN |
| Dataset, version | UNKNOWN |
| Split để chọn tham số; split để báo kết quả | UNKNOWN |
| Danh sách class và class mapping | UNKNOWN |
| Script inference chính thức, commit | `demo/grounding_dino_ppe_optimized_timing_yolosync.py`, bản tại commit `16810a2` (DEC-09, 2026-11-28) |
| Config, checkpoint, hash | UNKNOWN |
| Prompt mode, synonyms | UNKNOWN |
| Capture, display, per-class, NMS threshold | UNKNOWN |
| Evaluator chính thức, version | UNKNOWN |
| Định nghĩa AP, mAP, P, R, F1; cách xử lý class 0 GT | UNKNOWN |
| IoU, giới hạn số box | UNKNOWN |
| Cách xử lý ảnh lỗi hoặc thiếu output | UNKNOWN |
| Cách đo FPS: phần cứng, ranh giới, warm-up, batch, precision | UNKNOWN |
| Thông tin phải lưu cho mỗi run | UNKNOWN |

## Trạng thái phê duyệt thực thi
- Tại 2026-11-28, file này chưa ghi nhận lần chạy thí nghiệm nào được duyệt.
- Giới hạn của Priority Audit chỉ áp dụng cho phạm vi nêu ở DEC-05. Chúng không phải
  quy định của protocol và không cấm vĩnh viễn việc chạy hay phát triển sau này.
- Test đề xuất trong audit, gồm E3–E9, hiện chưa được duyệt.
- Quyền chạy cho từng task do owner quyết định khi giao task
  (xem `tasks/TASK_TEMPLATE.md`).

## Thay đổi protocol
Mỗi thay đổi cần phê duyệt của owner, được ghi vào `DECISIONS.md`, rồi cập nhật
bảng trên kèm ngày và mã quyết định.
