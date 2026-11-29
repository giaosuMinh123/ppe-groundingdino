# CLAUDE.md — Hướng dẫn làm việc cho AI assistant

Dự án: GroundingDINO PPE Detection.

> Claude Code tự nạp file này. **Không giả định** Claude Project, Gemini web (kể cả Skills)
> hay công cụ khác tự nạp nó. Ở các môi trường đó, hãy yêu cầu AI đọc file này,
> hoặc cung cấp nội dung trực tiếp.

## Đọc trước khi bắt đầu task
1. `docs/STATUS.md`
2. `docs/DECISIONS.md`
3. Tài liệu liên quan đến task:

| Cần biết | File |
|---|---|
| Mục tiêu, dataset, class | `docs/PROJECT_OVERVIEW.md` |
| Cấu trúc code, inference, timing, evaluation hiện tại | `docs/CODEBASE_MAP.md` |
| GroundingDINO gốc và phần đã thay đổi | `docs/UPSTREAM_BASELINE.md` |
| Phương pháp nghiên cứu được duyệt | `docs/EXPERIMENT_PROTOCOL.md` |
| Mẫu giao task | `docs/tasks/TASK_TEMPLATE.md` |

Chỉ đọc phần liên quan.

## Ngôn ngữ
- Trao đổi bằng tiếng Việt.
- Giữ nguyên code, identifier, command và thuật ngữ kỹ thuật.

## Nguồn thông tin
- GitHub repository và tài liệu của dự án là nguồn chính thức.
- Chat cũ chỉ để tham khảo lịch sử.
- Về hành vi code, source đúng phiên bản được ưu tiên hơn tài liệu. Nếu lệch, báo cho owner.
- Nếu tài liệu khác Project instructions, báo cho owner, không tự chọn.

## Nhãn độ tin cậy

| Nhãn | Ý nghĩa |
|---|---|
| `VERIFIED-STATIC` | Xác nhận bằng đọc source hoặc so hash. Không chứng minh hành vi khi chạy |
| `STATED` | Owner đã nói, chưa xác minh từ repo hay dữ liệu |
| `EXTERNAL` | Từ source hoặc tài liệu bên ngoài, có thể khác version đang dùng |
| `INFERENCE` | Suy luận kỹ thuật |
| `UNKNOWN` | Chưa đủ bằng chứng |

Không ghi một test là passed nếu chưa thực sự chạy. Không bịa kết quả.

## Bảo vệ code
- Giữ nguyên implementation GroundingDINO gốc, trừ khi owner cho phép thay đổi.
- Không đổi model architecture, inference behavior, evaluation metrics, threshold hay
  benchmark methodology ngoài phạm vi đã duyệt.
- Không xóa, đổi tên hay di chuyển file khi chưa được duyệt.
- Ưu tiên thay đổi nhỏ, đúng mục tiêu, hơn refactor rộng.

## Workflow cho task không đơn giản
1. Đọc source liên quan.
2. Giải thích hiện trạng, nêu đúng file path và function.
3. Nêu vấn đề và đề xuất kế hoạch.
4. **Chờ phê duyệt trước khi sửa code.**
5. Chỉ làm phạm vi đã duyệt.
6. Kiểm chứng bằng test hoặc thí nghiệm phù hợp, trong giới hạn được duyệt.
   Nếu không được phép chạy, ghi rõ là chưa kiểm chứng.
7. Review thay đổi, báo cáo kết quả và giới hạn.

## Cập nhật tài liệu
- Cập nhật khi có thay đổi đáng kể về quyết định, implementation, experiment protocol
  hoặc trạng thái. Mỗi thông tin có một file chính, file khác chỉ link tới.
- Khuyến nghị **không** tự thành quyết định.
- Cuối task: cập nhật handoff ngắn trong `docs/STATUS.md`, nếu task cho phép sửa file.
  Nếu không, gửi handoff trong câu trả lời.
