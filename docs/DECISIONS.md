# Decisions, Issues, Recommendations

## 1. Quyết định
Chỉ ghi điều owner hoặc Project instructions đã nêu rõ.

| ID | Quyết định | Nguồn |
|---|---|---|
| DEC-01 | Giữ nguyên GroundingDINO gốc trừ khi được cho phép; không đổi inference, metric, threshold, benchmark ngoài phạm vi duyệt | Project instructions |
| DEC-02 | Chờ phê duyệt trước khi sửa code | Project instructions |
| DEC-03 | ~~`NEW` là ứng viên, chưa được duyệt là bản chính thức~~ **Được thay bằng DEC-09** | Owner |
| DEC-04 | Priority Audit đã hoàn tất, là tham chiếu kỹ thuật hiện hành; không audit lại | Owner, 2026-11-28 |
| DEC-05 | **Chỉ áp dụng cho Priority Audit và bước làm tài liệu từ kết quả audit đó:** không chạy test Phần E, inference, evaluation, training, benchmark; không sửa code inference/evaluation; không thêm phase validation riêng. **Không phải giới hạn vĩnh viễn** cho việc phát triển dự án | Owner, 2026-11-28 |
| DEC-06 | Roadmap 8 stage là roadmap chính; Stage 4 dùng đúng bộ 8 file tài liệu, không thêm file | Owner, 2026-11-28 |
| DEC-07 | Phạm vi `combined` của audit không phải giới hạn vĩnh viễn của dự án | Owner, 2026-11-28 |
| DEC-08 | Khuyến nghị không tự thành quyết định. Tại 2026-11-28, E3–E9 không phải task được duyệt; đây không phải lệnh cấm vĩnh viễn | Owner, 2026-11-28 |
| DEC-09 | `demo/grounding_dino_ppe_optimized_timing_yolosync.py` là **script inference chính thức** của dự án. Quyết định này chưa chốt prompt mode, threshold, synonyms, evaluator hay cách đo FPS | Owner, 2026-11-28 |

DEC-06 thay thế mọi đề xuất cấu trúc tài liệu trước đó.

Hết phạm vi của DEC-05 không có nghĩa là một thí nghiệm hay thay đổi nào đã được
duyệt. Mỗi task mới theo DEC-01, DEC-02 và phạm vi được giao cho task đó.

## 2. Câu hỏi mở
- Q-01: **Đã giải quyết** (2026-11-28): `NEW` đã được thêm vào
  `project-documentation-init` (commit `16810a2`).
- Q-02: Prompt mode và threshold chính thức. (Script đã chốt ở DEC-09.)
- Q-03: Evaluator và định nghĩa metric chính thức.
- Q-04: Dataset, split và class mapping chính thức.
- Q-05: Cách đo FPS chính thức.

## 3. Vấn đề đã ghi nhận
Hành vi code xác nhận bằng đọc tĩnh. **Chưa biết vấn đề nào đã xảy ra trong kết quả thực tế.**

### 3.1. Rủi ro tính hợp lệ (Priority Audit; `NEW` và `EVAL`)
| ID | Rủi ro |
|---|---|
| D1 | So metric của `EVAL` với `yolo val` như cùng một phép đo |
| D2 | Hai model được chấm trên tập ảnh khác nhau (có thông tin `STATED` YOLO trên `val`, GroundingDINO trên test; chưa xác minh) |
| D3 | Ảnh lỗi hoặc thiếu output bị loại khỏi evaluation |
| D4 | Trộn output của nhiều run (thư mục output được dùng lại) |
| D5 | Class mapping không khớp |
| D6 | Trùng ID ảnh: ghi đè hoặc ghép nhầm |
| D7 | Thiếu CSV: box từ TXT được gán score 1.0 |
| D8 | Chọn threshold hoặc synonyms trên test set |
| D9 | Không truyền `combined` trong khi default là `per_class` |
| D10 | Không truy được script tạo ra số liệu |

### 3.2. Hành vi khác của `EVAL`
- Đường chéo confusion matrix có thể khác TP trong report.
- Nhãn "COCO style" trong khi AP là all-point.
- Đường overall PR chỉ xấp xỉ diện tích bằng mAP.
- Biểu đồ overlay và PR theo IoU bỏ class có `len(recall) <= 1`.
- Report không lưu đầy đủ điều kiện chạy; thư mục report dùng lại có thể còn file cũ.
- `--iou_sweep_classes` bị bỏ qua nếu thiếu `--map_sweep`.

### 3.3. Chất lượng và tái lập (Audit 03: **chỉ `OLD` và `EVAL`**)
| Mức | Nội dung |
|---|---|
| CRITICAL | C1 lỗi từng ảnh bị bắt và ảnh thiếu bị loại; C2 output cũ/trộn; C3 mapping theo thứ tự dòng; C4 trùng key |
| HIGH | H1 không có run manifest; H2 default `per_class`; H3 GPU thiếu `_C`; H4 `class_thresholds` không được kiểm tra; H5 dependency không pin/mâu thuẫn; H6 `strict=False`, không lưu hash/revision |
| MEDIUM | M1 Python 3.9; M2 class trùng có thể nhân đôi box; M3 không kiểm tra miền threshold; M4 giới hạn 256 token, ký tự tách trong synonym; M5 `speed.json` thiếu hoặc cũ; M6 `torch.load` không chỉ định `weights_only`; M7 report cũ |
| LOW | L1 thao tác lặp; L2 tham số bị bỏ qua; L3 `run_name` làm đường dẫn; L4 warm-up âm |

Các mã M1–M7 ở đây **khác** M1–M7 trong `UPSTREAM_BASELINE.md`.

So sánh `NEW`–`OLD` trước đó thấy các điểm sau vẫn còn ở `NEW`: bắt lỗi từng ảnh,
dùng lại thư mục output, trùng key, default `per_class`, không kiểm tra
`class_thresholds` và class trùng, cú pháp cần Python 3.10, `torch.load` và
`strict=False` không đổi, không có manifest. L1 được cải thiện một phần.
Các mục khác **chưa được đánh giá đầy đủ cho `NEW`**.

## 4. Khuyến nghị — CHƯA được chấp nhận
| ID | Khuyến nghị từ audit |
|---|---|
| REC-01 | Dùng một evaluator chung khi so GroundingDINO với YOLO |
| REC-02 | Mô tả đúng pipeline và metric khi báo cáo |
| REC-03 | Chọn threshold, synonyms trên validation set rồi khóa trước khi chấm test |
| REC-04 | Xác định version Ultralytics và kiểm tra tính khớp của dữ liệu, output |
| REC-05 | Kiểm chứng `NEW` trước khi dùng số liệu của nó làm kết quả chính thức |
| REC-06 | Thêm bước chặn lỗi, run manifest và khóa môi trường |

Việc ghi ở đây không cho phép thực hiện.

## 5. Về Priority Audit
Bộ tài liệu chỉ giữ phần tóm tắt, không có file lưu báo cáo đầy đủ.
Phân tích chi tiết từng khác biệt và danh sách test đề xuất nằm trong chat gốc,
không phải nguồn chính thức.
