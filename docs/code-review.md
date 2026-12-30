# Review code và chuẩn bị Tuần 2–3

## Phạm vi review

Repo hiện có pipeline đọc UCI HAR, thống kê dữ liệu và baseline Logistic Regression. Review này tập trung vào độ sẵn sàng khi chuyển sang MLP và Federated Learning (FedAvg), không thay đổi logic trong `har_data.py` hay các script hiện có.

## Điểm mạnh

| Điểm mạnh | Vị trí | Ý nghĩa |
|---|---|---|
| Có một nguồn đọc dữ liệu chung, kiểm tra đúng split `train`/`test` và chuyển nhãn từ 1–6 thành 0–5. | `har_data.py:46-59` | Giảm nguy cơ các script dùng khác quy ước nhãn hoặc đọc sai dữ liệu. |
| Kiểm tra số hàng của `X`, `y`, `subject` trước khi trả dữ liệu. | `har_data.py:51-54` | Phát hiện sớm việc ghép lệch mẫu, tránh huấn luyện với nhãn không tương ứng. |
| Kiểm tra đúng 561 đặc trưng và nhãn thuộc 6 lớp. | `har_data.py:55-58` | Tạo data contract phù hợp với đầu vào MLP 561 chiều. |
| Chặn subject trùng giữa train và test. | `har_data.py:62-73` | Giữ đánh giá theo người mới, hạn chế leakage giữa hai tập. |
| Baseline đã báo cáo cả Accuracy và Macro-F1, đồng thời lưu confusion matrix. | `scripts/baseline_logreg.py:28-50` | Có mốc so sánh và cách nhìn rõ hơn về các lớp dễ nhầm trước khi dùng MLP. |

## Rủi ro khi chuyển sang MLP/FedAvg

| Rủi ro | Vị trí liên quan | Hậu quả | Cách kiểm soát |
|---|---|---|---|
| Chưa có validation tách theo người trong tập train. | `har_data.py:62-73`, `scripts/baseline_logreg.py:28-38` | Dùng test để chọn epoch, learning rate hoặc kiến trúc sẽ làm kết quả test bị lạc quan và không còn là đánh giá cuối cùng. | Tách validation theo subject từ train; giữ nguyên test cho một lần báo cáo cuối. |
| Chưa cố định seed cho NumPy, PyTorch và các phép chia dữ liệu. | `scripts/baseline_logreg.py:22-38` | MLP và FedAvg có thể cho kết quả khác nhau giữa các lần chạy, khó tái lập và khó so sánh. | Dùng seed 42, ghi cấu hình chạy và seed cùng kết quả. |
| Chưa có code tạo client theo subject và chưa kiểm tra client rỗng/thiếu lớp. | `scripts/stats.py:28-48` | FedAvg có thể chia dữ liệu sai client hoặc làm một client học từ phân bố rất lệch; kết quả giữa các client khó giải thích. | Tạo một client cho mỗi subject train, kiểm tra số mẫu và phân bố nhãn trước mỗi round. |
| FedAvg chưa được cài đặt nên chưa có quy tắc rõ cho số client, local epoch và trọng số trung bình. | `README.md:16-29`, `docs/week1-plan.md:37-41` | Dễ vô tình trung bình đều thay vì trung bình theo số mẫu, hoặc so sánh centralized/FedAvg với cấu hình không công bằng. | Dùng trọng số `n_k / n`, ghi số client tham gia, local epochs và communication rounds. |
| MLP 561-64-6 có 36.358 tham số nhưng chưa có kiểm tra kích thước model và chi phí truyền. | `README.md:43-50` | Sai một lớp hoặc bias làm số tham số/chi phí truyền sai; khó đối chiếu giữa centralized và FedAvg. | Kiểm tra tổng tham số bằng công thức `561×64+64+64×6+6 = 36.358`; dùng cùng kiến trúc và dtype khi so sánh. |

## Kế hoạch cụ thể cho Tuần 2–3

1. **Mô hình thống nhất:** dùng MLP `561-64-6`, ReLU ở lớp ẩn và đầu ra 6 lớp. Tổng số tham số là **36.358**:
   `561×64 + 64 + 64×6 + 6 = 36.358`.
2. **Chia validation đúng cách:** lấy một số subject từ tập train làm validation, không chia ngẫu nhiên từng dòng. Các subject validation không được xuất hiện trong train con; test gốc chỉ dùng báo cáo cuối cùng.
3. **Tái lập:** đặt seed **42** cho NumPy, PyTorch và các thao tác chia; lưu seed, learning rate, batch size, số epoch và kết quả vào log.
4. **Trình tự thí nghiệm:** chạy centralized MLP trước, sau đó mới chạy FedAvg với cùng kiến trúc, loss, preprocessing và tiêu chí đánh giá.
5. **FedAvg theo subject:** mỗi subject train là một client. Server gửi model, client huấn luyện cục bộ, gửi cập nhật/model về server; server trung bình theo số mẫu của client, không trung bình đều.
6. **Đánh giá:** dùng validation theo người để chọn tham số và theo dõi hội tụ; chỉ sau khi chốt cấu hình mới chạy test một lần, báo cáo Accuracy và Macro-F1.
7. **Log cần có:** seed 42, số client, số round, local epochs, batch size, learning rate, số mẫu mỗi client, validation metrics theo round và chi phí truyền ước tính.

## Tiêu chí hoàn thành tối thiểu

- MLP chạy được với đầu vào `(n, 561)` và đầu ra nhãn `0..5`.
- Kiểm tra tự động xác nhận model có đúng 36.358 tham số.
- Validation không dùng subject của test và không dùng test để chỉnh tham số.
- Có kết quả centralized và FedAvg trên cùng test gốc, kèm Accuracy và Macro-F1.
- Có seed 42 và log đủ để chạy lại thí nghiệm.
