# Checklist lý thuyết — phải tự giải thích được không nhìn tài liệu

Giảng viên có thể hỏi bất kỳ ai. Tự kiểm tra từng mục bằng cách nói thành lời trong 30–60 giây.

## Bài toán và dữ liệu

- [ ] Đầu vào là 561 đặc trưng tính sẵn từ cảm biến điện thoại; đầu ra là một trong sáu hoạt động.
- [ ] Sáu hoạt động: đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng, nằm.
- [ ] Accelerometer đo gia tốc; gyroscope đo tốc độ góc (rad/s).
- [ ] Cách thu: 30 người đeo điện thoại ở thắt lưng, 50 Hz; mỗi mẫu là cửa sổ 2,56 giây (128 lần đo), hai cửa sổ liền nhau chồng 50%.
- [ ] Chia theo người: 21 người train, 9 người test, không ai ở cả hai tập → test cho biết mô hình có dùng được cho người mới không.

## Machine learning cơ bản

- [ ] Logistic Regression: mô hình tuyến tính, dùng để kiểm tra dữ liệu có đọc đúng không.
- [ ] MLP 561-64-6: 561 đầu vào, 64 nút ẩn ReLU, 6 đầu ra; 36.358 tham số.
- [ ] Epoch: một lượt học hết dữ liệu. Batch size: số mẫu mỗi lần cập nhật. Learning rate: độ lớn bước cập nhật.
- [ ] Train để học, validation để chọn tham số, test chỉ để báo cáo cuối cùng.
- [ ] Accuracy: tỷ lệ đoán đúng. Macro-F1: trung bình F1 của sáu lớp, lớp nào cũng tính ngang nhau.

## Federated Learning

- [ ] Mỗi người trong tập train là một client.
- [ ] Một communication round gồm 4 bước: server gửi global model → client huấn luyện cục bộ → client gửi trọng số về (không gửi dữ liệu gốc) → server lấy trung bình trọng số theo số mẫu (FedAvg).
- [ ] Ví dụ tính tay: (100 × 0,2 + 300 × 0,6) / 400 = 0,5. Chia đều chỉ được 0,4 vì bỏ qua số mẫu của từng client.
- [ ] Non-IID: dữ liệu các client không cùng phân bố; FL có thể hội tụ chậm hơn vì điều này.
- [ ] Chi phí truyền: khoảng 8PK byte mỗi round; với 21 client khoảng 6,1 MB.
- [ ] Riêng tư: dữ liệu gốc không rời client, nhưng FL không bảo đảm riêng tư tuyệt đối. Không viết “bảo mật tuyệt đối” trong slide.

## Giới hạn cần nêu được khi bị hỏi sâu

- [ ] Điện thoại đo chuyển động của chính nó tại vị trí đeo (eo), không “nhìn” hoạt động của con người.
- [ ] Đứng yên nhưng lắc điện thoại đều theo nhịp có thể bị nhầm thành đi bộ.
- [ ] Đổi vị trí đặt điện thoại (cầm tay, túi khác) so với lúc thu dữ liệu làm độ chính xác giảm — placement shift.
- [ ] SITTING và STANDING dễ nhầm nhất; xem confusion matrix trong `results/tables/`.

## Tài liệu phải đọc

| Tài liệu | Mức đọc | Người đọc sâu |
|---|---|---|
| File hướng dẫn của giảng viên (4 trang) | Cả nhóm | Cả nhóm |
| [1] UCI HAR — trang mô tả + README trong dataset | Cả nhóm | Người A |
| [2] McMahan, FedAvg — abstract, introduction, thuật toán | Cả nhóm | Người C |
| [3] Kairouz, tổng quan FL — phần giới thiệu + non-IID | Cả nhóm | Người C |
| PyTorch basics — tensor, DataLoader, vòng lặp train | Người B | Người B |
