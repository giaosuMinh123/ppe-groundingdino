# Project Overview

Nhãn độ tin cậy: xem `CLAUDE.md`.

## Mục tiêu
Workspace cho việc development, inference, evaluation và benchmarking của
PPE Detection dựa trên GroundingDINO. (Nguồn: mô tả Claude Project.)

## Thành phần chính
- Bản sao GroundingDINO, kèm script custom trong `demo/`. `VERIFIED-STATIC`
- Script inference chính thức: `demo/grounding_dino_ppe_optimized_timing_yolosync.py`
  (DEC-09).
- Config có trong repo: `groundingdino/config/GroundingDINO_SwinT_OGC.py`
  (`num_queries=900`, `max_text_len=256`, text encoder `bert-base-uncased`,
  `sub_sentence_present=True`). `VERIFIED-STATIC`
- Config và checkpoint dùng cho kết quả đã báo cáo: `UNKNOWN`.

## Repository
- GitHub: `giaosuMinh123/ppe-groundingdino`
- Snapshot đã audit: `334088e0798a791b9a0c62df09218334fc26c3fa`
- `demo/grounding_dino_ppe_optimized_timing_yolosync.py` được thêm sau đó, ở commit
  `16810a28eb2a9f8363ecf8d6ddea6df02e30f999` trên branch `project-documentation-init`.
  Tại lần kiểm tra 2026-11-28, file chưa có trên `main`.
- File này là code custom (xem `CODEBASE_MAP.md`).

## Class definitions

### `demo/classes.txt`: 17 class `VERIFIED-STATIC`
Hai script `grounding_dino_ppe_optimized_timing.py` và `evaluate_visualize.py`
(`load_class_names`) bỏ dòng rỗng, chuyển tên về chữ thường, và dùng
**thứ tự dòng làm class ID**, bắt đầu từ 0.

| ID | Class | ID | Class |
|---|---|---|---|
| 0 | person | 9 | gloves |
| 1 | ear | 10 | helmet |
| 2 | ear-muffs | 11 | hands |
| 3 | face | 12 | head |
| 4 | face-guard | 13 | medical-suit |
| 5 | face-mask | 14 | shoes |
| 6 | foot | 15 | safety-suit |
| 7 | tool | 16 | safety-vest |
| 8 | glasses | | |

### `demo/synonyms.json` `VERIFIED-STATIC`
| Class | Text trong file |
|---|---|
| ear-muffs | earmuffs |
| face-guard | face guard |
| face-mask | face mask |
| medical-suit | medical suit |
| safety-suit | safety suit |
| safety-vest | safety vest |

11 class còn lại giữ nguyên tên. File này có được dùng trong các run hay không: `UNKNOWN`.

### Các danh sách khác `VERIFIED-STATIC`
- `demo/classes_5.txt`: **đã xóa** ở commit `c510687`. Nội dung tại `334088e`:
  `helmet`, `lamp`, `mask`, `shoes`, `suit`. Mục đích sử dụng và lý do xóa: `UNKNOWN`.
- Danh sách hard-code trong pipeline P1 không khớp `classes.txt`:

| File trong `demo/` | Số class | Cách viết đáng chú ý |
|---|---|---|
| `compare_yolo_txt.py` | 16 | `ear-mufs`, `head` |
| `overall_eval_from_compare_csv.py` | 16 | `ear-mufs`, `hea` |

Lịch sử: `inference_on_a_image_3.py` (tại `334088e`) cũng hard-code 16 class, với cách
viết `ear-mufs`, `hea`. File đã xóa ở commit `9da03de`. Trạng thái P1: xem
`CODEBASE_MAP.md`, mục 4.

Danh sách nào khớp với dataset: `UNKNOWN`.

## Thông tin `STATED` (từ chat trước, cần owner xác nhận lại)
- Dataset là SH17, 17 class.
- Test set có 1620 ảnh, label định dạng YOLO TXT.
- Có một YOLO model train trên SH17, dùng để so sánh: mAP50 0.522 trên tập `val`,
  chạy `val` trên Colab CPU. Con số này chưa được kiểm chứng.
- Giảng viên yêu cầu FPS và biểu đồ AP.
- Muốn mAP là trung bình cộng AP của các class.
- Môi trường làm việc: Windows (VS Code, PowerShell) và Colab.
- Fine-tune GroundingDINO từng được nhắc tới; chưa có quyết định nào được ghi nhận.

## `UNKNOWN`
- Nguồn và version dataset, định nghĩa class chính thức, kích thước từng split.
- YAML của YOLO và thứ tự class của YOLO model.
- Kết quả chính thức của dự án.
