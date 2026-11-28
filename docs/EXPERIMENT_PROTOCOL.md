# Experiment Protocol

## Trạng thái: NOT YET APPROVED

Chưa có phương pháp thí nghiệm nào được ghi nhận là đã duyệt.

File này **chỉ chứa phương pháp được owner phê duyệt rõ ràng**. Những thứ sau
không phải protocol:
- Default trong code, hoặc hành vi hiện tại của evaluator (xem `CODEBASE_MAP.md`).
- Phạm vi của một audit. Audit tập trung vào `combined` không biến nó thành mode
  chính thức, cũng không giới hạn dự án.
- Khuyến nghị và test đề xuất trong các audit.
- Yêu cầu `STATED` chưa được chốt thành protocol (xem `PROJECT_OVERVIEW.md`).

## Các mục cần owner phê duyệt
| Mục | Giá trị được duyệt |
|---|---|
| Câu hỏi nghiên cứu, đối tượng so sánh | UNKNOWN |
| Dataset, version | UNKNOWN |
| Split để chọn tham số; split để báo kết quả | UNKNOWN |
| Danh sách class và class mapping | UNKNOWN |
| Script inference chính thức, commit | UNKNOWN |
| Config, checkpoint, hash | UNKNOWN |
| Prompt mode, synonyms | UNKNOWN |
| Capture, display, per-class, NMS threshold | UNKNOWN |
| Evaluator chính thức, version | UNKNOWN |
| Định nghĩa AP, mAP, P, R, F1; cách xử lý class 0 GT | UNKNOWN |
| IoU, giới hạn số box | UNKNOWN |
| Cách xử lý ảnh lỗi hoặc thiếu output | UNKNOWN |
| Cách đo FPS: phần cứng, ranh giới, warm-up, batch, precision | UNKNOWN |
| Thông tin phải lưu cho mỗi run | UNKNOWN |

## Giới hạn hiện tại về thực thi
- Không chạy các test trong Phần E của Priority Audit.
- Các test đề xuất, gồm E3–E9, không phải task đã duyệt.
- Không chạy inference, training, evaluation hay benchmark khi chưa có phê duyệt mới.
- Không thêm phase validation thực nghiệm riêng.

## Thay đổi protocol
Mỗi thay đổi cần phê duyệt của owner, được ghi vào `DECISIONS.md`, rồi cập nhật
bảng trên kèm ngày và mã quyết định.
