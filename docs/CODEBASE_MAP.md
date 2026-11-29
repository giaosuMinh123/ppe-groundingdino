# Codebase Map

Mô tả **hành vi code hiện tại**. Đây không phải phương pháp nghiên cứu được duyệt
(xem `EXPERIMENT_PROTOCOL.md`). Trừ khi ghi khác, thông tin là `VERIFIED-STATIC`
tại commit `334088e`. Thông tin và số dòng của `NEW` gắn với file tại commit
`16810a2`. Chưa có script nào được chạy trong các audit.

## 1. Ký hiệu
| Ký hiệu | File |
|---|---|
| `OLD` | `demo/grounding_dino_ppe_optimized_timing.py` tại `334088e` |
| `NEW` | `demo/grounding_dino_ppe_optimized_timing_yolosync.py` tại `16810a2` |
| `EVAL` | `demo/evaluate_visualize.py` |

`NEW` là **script inference chính thức** của dự án, theo quyết định của owner ngày
2026-11-28 (DEC-09). File được thêm vào branch `project-documentation-init` ở commit
`16810a2`; tại lần kiểm tra 2026-11-28 chưa có trên `main`. SHA-256 trùng với bản đã
được phân tích tĩnh:
`f078f7c03bb8b9cba773bc26a6ac83dab431f864d2291169597a33849df10e94`.

Quyết định này không chứng minh file đã chạy, đã được kiểm chứng, hay đã tạo ra
số liệu nào. `OLD` vẫn được giữ trong repo.

## 2. Cấu trúc (83 file tại `334088e`; 92 file tại `16810a2`; 89 file tại `c510687`)
| Đường dẫn | Nội dung |
|---|---|
| `groundingdino/` | 42 file: `config/`, `datasets/`, `models/`, `util/` |
| `demo/` | Script upstream và custom |
| `docs/` | Tài liệu dự án (thêm sau `334088e`) |
| `.asset/` | Ảnh của upstream |
| Thư mục gốc | Build, môi trường, `README.md`, `Makefile`, `local_changes.patch`, `CLAUDE.md` |

Chín file thêm sau `334088e`: `demo/grounding_dino_ppe_optimized_timing_yolosync.py`,
`CLAUDE.md`, 6 file trong `docs/` và `docs/tasks/TASK_TEMPLATE.md`.

Ba file custom đã bị xóa khỏi branch `project-documentation-init` sau đó (xem cuối
mục 3). Trạng thái này được kiểm tra tại `c510687`.

Phân loại upstream và custom: `UPSTREAM_BASELINE.md`.

## 3. File custom trong `demo/`
| File | Vai trò, function chính |
|---|---|
| `grounding_dino_ppe_optimized_timing_yolosync.py` | **Script inference chính thức** (DEC-09), thêm ở commit `16810a2`; xem mục 5 |
| `grounding_dino_ppe_optimized_timing.py` | Inference ảnh hoặc thư mục (`per_class` và `combined`), có đo thời gian |
| `evaluate_visualize.py` | Metric, report, biểu đồ |
| `compare_yolo_txt.py` | P1: so GT với prediction của một ảnh |
| `batch_infer_and_compare.py` | P1: chạy hàng loạt qua `subprocess` cho `pexels-photo-*.jpeg` |
| `overall_eval_from_compare_csv.py` | P1: tổng hợp TP/FP/FN, P/R/F1 |
| `draw_GT_boxes.py` | Vẽ GT box |
| `classes.txt` | Danh sách class |
| `synonyms.json`, `descriptions.json` | Mapping tên class sang text |
| `packages_backup.txt` | Danh sách package; có vẻ là snapshot môi trường (`INFERENCE`) |

Ở thư mục gốc: `Makefile` (target `infer` gọi `demo/inference_on_a_image.py`)
và `local_changes.patch`.

### File custom đã xóa
Không còn trên `project-documentation-init` tại `c510687`. Mô tả dưới đây là lịch sử,
theo file tại `334088e`. Lý do xóa chưa được ghi nhận.

| File trong `demo/` | Commit xóa | Vai trò trước khi xóa |
|---|---|---|
| `grounding_dino_ppe_optimized.py` | `f916e29` | Inference ảnh hoặc thư mục; `per_class` và `combined`. Theo đọc tĩnh, `OLD` so với file này chỉ thêm dòng (đo thời gian) |
| `inference_on_a_image_3.py` | `9da03de` | P1: inference một ảnh, mỗi prompt một forward; class, prompt, threshold hard-code |
| `classes_5.txt` | `c510687` | Danh sách class |

## 4. Hai pipeline custom
```text
P1: batch_infer_and_compare.py
      ├─ --inference_script <path>   (script cũ inference_on_a_image_3.py đã xóa)
      └─ compare_yolo_txt.py       → comparison_*.txt/.csv
    overall_eval_from_compare_csv.py (chạy riêng) → overall_evaluation.txt/.csv

P2: NEW (chính thức)                         → pred-<id>.csv/.txt/.jpg + speed.json
    OLD                                      → pred-<id>.csv/.txt/.jpg + speed.json
    evaluate_visualize.py (chạy riêng)       → report, CSV, JSON, PNG
```
`NEW` là script inference chính thức của nhánh P2. Theo đọc tĩnh, format và tên file
CSV/TXT/JPG giữ như `OLD`.

**Trạng thái P1:** thiếu script inference cũ. Tại `c510687`,
`batch_infer_and_compare.py` bắt buộc tham số `--inference_script`; help của tham số
này vẫn ghi `inference_on_a_image_3.py` (L26–30). Script gọi file được truyền vào,
rồi chờ `pred-<id>.txt` (L127–143). Chưa có quyết định bỏ P1. Chưa có script nào được
công nhận là bản thay thế, và `inference_on_a_image.py` **chưa** được công nhận là
tương đương. Khả năng chạy P1 với script khác: chưa kiểm chứng.

Pipeline và script nào tạo ra số liệu đã báo cáo: `UNKNOWN`.

## 5. Inference trong `NEW`, mode `combined`
Script có hai mode, **default là `per_class`** (L555). Muốn chạy `combined` phải
truyền `--prompt_mode combined`. Phân tích chi tiết các audit gần nhất tập trung
vào `combined`; điều này không giới hạn phạm vi của dự án.

| Bước | Function / dòng trong `NEW` |
|---|---|
| Đọc ảnh, resize 800/1333, tạo tensor `uint8` | `load_image_uint8` L196–201 |
| Chuyển device, normalize | `preprocess_on_device` L204–215 |
| Load model (`strict=False`), chuyển device một lần | `load_model` L228–237 |
| Caption, token spans, positive map, cache theo `(search_terms, device)` | `build_caption_and_token_spans` L154–173, `get_text_inputs` L243–253 |
| Forward, score trung bình token, lọc `> capture_threshold`, `batched_nms` theo class | `get_grounding_output_multiclass` L260–321 |
| ID ảnh, map class ID, ghi output | `process_one_image` L443–534 (ID: L450–452; map: L496) |

| Tham số | Default | Dòng |
|---|---|---|
| `--capture_threshold` | 0.05 | L566 |
| `--box_threshold` (hiển thị) | 0.35 | L574 |
| `--nms_threshold` | 0.5 | L586 |
| `--speed_warmup` | 3 | L600 |

Đây là **default của code**, không phải giá trị được duyệt cho thí nghiệm.
`--class_thresholds` có thể thay ngưỡng hiển thị theo class (L512–515).

| Output | Nội dung |
|---|---|
| `pred-<id>.csv` | `class_id,x_center,y_center,width,height,score`; mọi box còn lại sau capture và NMS |
| `pred-<id>.txt` | Không có score; chỉ box đạt ngưỡng hiển thị |
| `pred-<id>.jpg` | Ảnh vẽ box hiển thị |
| `speed.json` | Số liệu timing |

Box là `cxcywh` chuẩn hóa. `<id>` là phần sau dấu `-` cuối của tên ảnh.

### `NEW` so với `OLD`
- Tách load ảnh; normalize trên device (`OLD`: CPU).
- Chuyển model một lần (`OLD`: gọi mỗi ảnh).
- Cache text; gom candidate bằng một lần `mask.nonzero()`.
- `batched_nms` chạy trên device (`OLD`: CPU).
- Đổi ranh giới timing. Format CSV/TXT/JPG giữ nguyên.
- `load_image` (L179–190) không còn được gọi, dù docstring vẫn nhắc tới (L206, L274).
  Lệnh ví dụ ở L45 và L48 còn ghi tên `grounding_dino_ppe_optimized.py`, file đã xóa.
  `OLD` (L45, L48) và docstring của `EVAL` (L23) cũng còn ghi tên này.

Prediction của hai bản có bằng nhau về số hay không: `UNKNOWN`.
`EXTERNAL`: source `torchvision` nhánh `main` chọn thuật toán `batched_nms` theo
số box với ngưỡng khác nhau giữa CPU và device khác. Version đang dùng: `UNKNOWN`.

### Timing
| Thành phần | `OLD` | `NEW` |
|---|---|---|
| Đọc, decode, resize, tạo tensor | Trong preprocess | `load_ms`, không tính vào FPS |
| Normalize, chuyển ảnh lên device | Preprocess | Preprocess |
| `model.to` | Preprocess | Không tính |
| Forward (gồm text encoder) | Inference | Inference |
| Phần còn lại của hàm inference | Postprocess | Postprocess |
| Lọc hiển thị, ghi file, vẽ | Không tính | Không tính |

- FPS = `1000 / (mean preprocess + mean inference + mean postprocess)`.
- Mặc định bỏ 3 ảnh warm-up; nếu có không quá 3 ảnh thì tính tất cả.
- `NEW` thêm key `load_ms_not_in_fps` vào `speed.json` (L673; khối tóm tắt tốc độ
  L658–677). `preprocess_ms`, `total_ms`, `fps` giữ tên nhưng **đổi nghĩa**, nên
  không so trực tiếp FPS của `OLD` và `NEW`.
- Không phải FPS end-to-end. Chỉ có mean.
- Comment nói cách đo khớp Ultralytics; sự tương đương **chưa được xác minh**.
  `EXTERNAL`: so với Ultralytics hiện tại, ranh giới gần nhưng khác về preprocess,
  postprocess, workload inference và warm-up.

## 6. Evaluation hiện tại (`EVAL`)
| Thành phần | Hành vi |
|---|---|
| Tập ảnh | Chỉ chấm ảnh có cả GT và prediction (`match_keys`, L227–248) |
| P/R/F1 | Từ TXT; ghép cùng class, một-một, ưu tiên IoU cao nhất (L309–391) |
| Overall P/R/F1 | Micro (L589–591) |
| AP | Từ CSV; ghép theo score giảm dần (L487–505); all-point `voc_ap` (L446–453) |
| mAP | Trung bình AP của **mọi** class trong file class (L593), kể cả class 0 GT (AP = 0) |
| mAP@[.5:.95] | Chỉ khi có `--map_sweep` (`compute_map_sweep`, L548–575) |
| Confusion matrix | Không xét class khi ghép; theo IoU; hàng GT, cột prediction (L394–440) |
| Thiếu CSV | Dùng TXT, score = 1.0; thiếu TXT thì coi ảnh không có prediction (L148–194) |
| `--iou_threshold` | Default 0.5; là IoU khi matching, khác NMS threshold |

Docstring `voc_ap` ghi "COCO style", nhưng cách tính là all-point. **Không coi đây
là số COCO chính thức.**

### So với Ultralytics
Version Ultralytics dự án đã dùng: **`UNKNOWN`**, nên chưa kết luận được gì cho bản đó.
Bảng dưới so với tài liệu và source **hiện tại** (`EXTERNAL`, đọc ngày 2026-11-28,
không khóa version, không có số dòng).

| Hạng mục | Kết quả |
|---|---|
| Quy tắc ghép box khi tính AP; chỉ ghép cùng class; các mức IoU | Giống |
| Class có GT nhưng không có prediction | Giống: AP = 0 |
| P/R | Khác: `EVAL` tại ngưỡng của TXT, tổng micro; Ultralytics tại confidence cho F1 trung bình làm mượt cao nhất, lấy trung bình theo class |
| Nội suy AP | Khác: all-point và 101 điểm |
| Class không có GT | Khác: `EVAL` tính; Ultralytics loại |
| Default confidence, NMS IoU | Khác: `yolo val` 0.001 và 0.7; `NEW` 0.05 và 0.5 |
| Confusion matrix | Khác thứ tự ghép và bố cục hàng/cột; confidence thực tế khi `val`: `UNKNOWN` |
| Thiếu output | Khác: `EVAL` loại ảnh |
| Giới hạn số prediction | Khác: `yolo val` có `max_det` (default 300, có thể tự tăng); `EVAL` không có |
| mAP50-95 | Cấu trúc tương tự, giá trị không cùng định nghĩa |
| Công thức IoU của Ultralytics | `UNKNOWN` |

**Không so trực tiếp mAP/P/R của `EVAL` với số của `yolo val` như cùng một phép đo.**
Chiều chênh lệch tổng hợp: `UNKNOWN`.

## 7. Dependency và môi trường
Phần này đến từ Audit 03, **chỉ xét `OLD` và `EVAL`**. Chưa có audit dependency
đầy đủ cho `NEW`.

- `OLD` import `torch`, `torchvision`, NumPy, Pillow. Đường import của model còn cần
  `transformers`, `timm`, `addict`, `yapf`, `cv2`, Matplotlib, `pycocotools`.
- `EVAL` cần NumPy, Matplotlib.
- Cần checkpoint, tokenizer và weight `bert-base-uncased`.

| File | Khai báo |
|---|---|
| `requirements.txt` | Phần lớn không pin; không khai báo trực tiếp Matplotlib, Pillow |
| `environment.yaml` (giống upstream) | Python 3.9.18, torch 2.0.1, CUDA 11.8, transformers 4.33.2 |
| `Dockerfile` (giống upstream) | torch 2.1.2, CUDA 12.1; clone upstream không pin commit |
| `demo/packages_backup.txt` | torch 2.11.0+cpu, torchvision 0.26.0+cpu, transformers 4.30.2, timm 1.0.26 |

- `OLD` dùng `str | None` không có `from __future__ import annotations`, nên cần
  Python 3.10 trở lên (`INFERENCE` theo ngữ nghĩa Python). `NEW` cũng có chú thích
  này ở L116.
- Khi có GPU mà import custom op `_C` lỗi, đọc tĩnh cho thấy không có fallback
  trên GPU (`ms_deform_attn.py`).
- Môi trường thực tế đã tạo kết quả: `UNKNOWN`.
