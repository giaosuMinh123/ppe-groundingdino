# Upstream Baseline

## 1. Baseline
- Upstream: `IDEA-Research/GroundingDINO`
- Commit tham chiếu: `856dde20aee659246248e20734ef9ba5214f5e44`
- Cách xác định: so blob qua 84 commit lấy được từ default branch; đây là commit khớp
  nhiều file nhất. `VERIFIED-STATIC`
- Giới hạn của phương pháp so blob: đây là baseline khớp nhất về **nội dung**, không
  tự chứng minh repo được tạo từ đúng commit đó. Chưa xét branch khác. Không so file mode.

## 2. Phân loại file tại `334088e` (dữ liệu lịch sử)

Bảng này là kết quả audit của 83 file tại `334088e`, không tính các file thêm sau.

| Phân loại | Số lượng | Nội dung |
|---|---|---|
| Verified upstream (blob giống hệt) | 63 | Gồm 40/42 file trong `groundingdino/`, `README.md`, `LICENSE`, `Dockerfile`, `environment.yaml`, `requirements.txt`, `docker_test.py`, `demo/test_ap_on_coco.py` |
| Modified upstream | 4 | Mục 3 |
| Custom (không thấy trong lịch sử upstream đã so) | 15 | `Makefile`, `local_changes.patch`, 13 file trong `demo/` (xem `CODEBASE_MAP.md`) |
| Likely upstream | 1 | `groundingdino/version.py` |

- "Custom" không có nghĩa là viết mới từ đầu.
- Trong 13 file custom của `demo/`, 3 file đã bị xóa sau đó trên
  `project-documentation-init` (xem "File custom đã xóa" trong `CODEBASE_MAP.md`).
  Số liệu trong bảng vẫn giữ theo `334088e`.
- `version.py`: đường dẫn có trong lịch sử upstream, chưa so blob bản cũ; có thể được
  `setup.py` (`write_version_file`) sinh ra (`INFERENCE`).

### Bổ sung custom sau `334088e` (không tính vào bảng trên)
| File | Commit | Phân loại, trạng thái |
|---|---|---|
| `demo/grounding_dino_ppe_optimized_timing_yolosync.py` | `16810a2` | Custom; script inference chính thức của dự án (DEC-09) |

File này không nằm trong đợt so blob phân loại 83 file. Việc ghi là custom theo
owner (`STATED`). "Chính thức" không có nghĩa đây là GroundingDINO gốc.
Các file tài liệu thêm sau `334088e` không thuộc phân loại code này.

## 3. File upstream đã sửa `VERIFIED-STATIC`
| File | Thay đổi |
|---|---|
| `demo/inference_on_a_image.py` | **Đổi hành vi inference:** thêm NMS không tách class (0.5); default `box_threshold` 0.3 → 0.5, `text_threshold` 0.25 → 0.5; viết lại nhánh `token_spans`; thêm xuất YOLO TXT và map phrase sang class; đổi tên output; bỏ mask |
| `groundingdino/models/GroundingDINO/csrc/MsDeformAttn/ms_deform_attn_cuda.cu` | `value.type()` → `value.scalar_type()` |
| `setup.py` | Bỏ `install_torch()`; đổi cách import `BuildExtension`; thêm `-allow-unsupported-compiler` |
| `test.ipynb` | Metadata |

- **Không dùng bản `demo/inference_on_a_image.py` trong repo làm baseline gốc.**
  Dùng file tại commit `856dde2`.
- Ảnh hưởng của thay đổi `.cu` và `setup.py` khi build/chạy: `UNKNOWN`.
- `local_changes.patch` (UTF-16 LE, CRLF) ghi đúng 4 file này, chiều upstream → hiện tại;
  thay đổi đã nằm trong `334088e`. Bản chuyển sang UTF-8 apply được lên upstream;
  khác biệt còn lại ở ký tự non-ASCII. Chưa thử apply file UTF-16 gốc.

## 4. Pipeline PPE (`combined`) khác GroundingDINO gốc
Ký hiệu: `UP` = `demo/inference_on_a_image.py`, `UPT` = `demo/test_ap_on_coco.py`,
đều tại `856dde2`. `NEW` = `demo/grounding_dino_ppe_optimized_timing_yolosync.py`
(xem `CODEBASE_MAP.md`).

**Giữ lại theo đọc tĩnh:** cách load checkpoint (`strict=False`), transform 800/1333,
forward `no_grad`, sigmoid, box `cxcywh` chuẩn hóa.

| ID | Hạng mục | Gốc | `NEW` | Tác động tiềm năng |
|---|---|---|---|---|
| M1 | Caption | `UP`: text tự do; `UPT`: `a . b . c .` | Ghép từ file class, có thể dùng synonyms | HIGH khi dùng synonyms; LOW so với `UPT` khi không dùng |
| M2 | Positive map | `UP`: span tùy chọn; `UPT`: có | Tự tạo span | HIGH so với `UP` mặc định; LOW so với `UPT` |
| M3 | Score | `UP` mặc định: max token; `UP` span mode, `UPT`: trung bình | Trung bình token | Như M2 |
| M4 | Chọn candidate | `UP`: max > 0.3; `UPT`: top 300 cặp query × class | Mọi cặp > 0.05 | HIGH |
| M5 | Gán class | `UP`: decode phrase với `text_threshold` 0.25; `UPT`: index | Index, rồi map về class ID | HIGH so với `UP`; LOW so với `UPT` |
| M6 | NMS | `UP`, `UPT` không có trong postprocess | Theo class, 0.5 | HIGH |
| M7 | Output | `UP`: JPG; `UPT`: box pixel cho evaluator | CSV, TXT, JPG | MEDIUM: không đổi score, nhưng đổi tập box được chấm |

- Nhóm chỉ đổi cách cài đặt: nạp/chuyển model một lần, cache text, gom candidate
  (cách gom so với `OLD` giữ nguyên tập và thứ tự theo logic).
- Có thể lệch số học: normalize trên device, NMS trên device. Mức lệch: `UNKNOWN`.
- Các mức LOW/MEDIUM/HIGH là đánh giá kỹ thuật (`INFERENCE`), **không phải kết quả đo**.
- Chênh lệch số về box, score, P/R, mAP: **`UNKNOWN`**.

`UPT` có multi-label và score trung bình token, nên hai đặc điểm này có tiền lệ upstream.
Nên mô tả `NEW` là **bản thích nghi của GroundingDINO cho PPE**, không gọi là
inference gốc.

## 5. Quy tắc
Giữ nguyên implementation GroundingDINO gốc, trừ khi owner cho phép thay đổi.
Mọi thay đổi vào file upstream phải được duyệt và ghi lại ở đây.
