# Human Activity Recognition with Federated Learning (UCI HAR)

Nhận dạng 6 hoạt động của con người từ dữ liệu cảm biến điện thoại — đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng, nằm — và so sánh huấn luyện tập trung với Federated Learning (FedAvg) trên bộ dữ liệu UCI HAR.

> Đồ án cơ sở — Đề tài 06. GVHD: Nguyễn Công Lượng, Phenikaa University.

## Bài toán

- **Đầu vào:** 561 đặc trưng đã trích sẵn từ gia tốc kế và con quay hồi chuyển của điện thoại.
- **Đầu ra:** một trong sáu hoạt động: `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`.
- **Dữ liệu:** UCI HAR — 30 người đeo điện thoại Samsung Galaxy S II ở eo, cảm biến 50 Hz, mỗi mẫu là cửa sổ 2,56 giây (128 lần đo), hai cửa sổ liền nhau chồng lấp 50%.
- **Chia tập theo người:** 21 người cho train (7.352 mẫu), 9 người cho test (2.947 mẫu), không trùng người nào. Kết quả test vì thế cho biết mô hình có dùng được cho người mới hay không.

## Federated Learning trong đề tài

Mỗi người trong tập train là một **client**. Một communication round gồm bốn bước:

1. Server gửi global model xuống các client.
2. Mỗi client huấn luyện cục bộ trên dữ liệu của mình.
3. Client gửi trọng số mô hình mới về server — **không gửi dữ liệu gốc**.
4. Server tính trung bình trọng số theo số mẫu của từng client (FedAvg) để tạo global model mới.

Công thức FedAvg (trọng số theo số mẫu):

```text
w <- Σ_k (n_k / n) * w_k
```

trong đó `n_k` là số mẫu của client `k`, `n` là tổng số mẫu của các client tham gia.

Ví dụ tính tay: client 1 có 100 mẫu với trọng số 0,2; client 2 có 300 mẫu với trọng số 0,6.

```text
(100 × 0,2 + 300 × 0,6) / 400 = 0,5
```

Nếu chia đều thì chỉ được 0,4, vì cách đó bỏ qua việc client 2 có nhiều dữ liệu hơn.

**Non-IID** là tình huống dữ liệu của các client không cùng phân bố — mỗi người có dáng đi khác nhau và số mẫu theo hoạt động khác nhau — nên FedAvg có thể hội tụ chậm hơn so với huấn luyện tập trung.

**Riêng tư:** dữ liệu gốc không rời client trong quy trình FL, nhưng FL **không tự bảo đảm riêng tư tuyệt đối**. Không viết “bảo mật tuyệt đối” trong báo cáo/slide.

**Chi phí truyền:** một lần tải lên hoặc xuống mô hình MLP `561-64-6` (36.358 tham số, float32) tốn khoảng `36.358 × 4 = 145.432 byte`. Với 21 client, mỗi round (tải xuống + tải lên đầy đủ) tốn khoảng `8 × 36.358 × 21 ≈ 6,1 MB` (không kể overhead).

## Mô hình

- `Logistic Regression` — baseline tuyến tính để kiểm tra dữ liệu có đọc đúng không.
- `MLP 561-64-6` — 561 đầu vào, 64 nút ẩn với ReLU, 6 đầu ra; tổng **36.358 tham số**. Đây là mô hình dùng chung cho cả Centralized lẫn FedAvg để so sánh công bằng.
- Chỉ số báo cáo: **Accuracy** và **Macro-F1** (trung bình F1 của sáu lớp, lớp nào cũng tính ngang nhau).
- Quy tắc vàng: dùng **train** để học, **validation** (tách theo người từ tập train) để chọn tham số và vẽ đường hội tụ; **test** chỉ dùng để báo cáo cuối cùng, không dùng để chỉnh thuật toán.

## Cấu trúc repo

```text
har_data.py                 Đọc UCI HAR, kiểm tra layout, chuyển nhãn 1..6 -> 0..5
scripts/
  stats.py                  Thống kê theo subject và nhãn (Tuần 1, Người A)
  baseline_logreg.py        Baseline Logistic Regression + confusion matrix (Người B)
docs/
  week1-plan.md             Kế hoạch tuần 1 theo ngày, phân công A/B/C
  theory-checklist.md       Danh sách ý phải tự giải thích được (dùng để tự luyện vấn đáp)
results/
  figures/                  Biểu đồ PNG đưa vào slide
  tables/                   Bảng CSV + metrics của các lần chạy
tests/                      Kiểm thử nhỏ cho bộ đọc dữ liệu
notebooks/                  Notebook khám phá (tuỳ chọn)
```

## Dữ liệu

Bộ dữ liệu không nằm trong repo này (file lớn) — tải từ UCI:

- UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones>

Sau khi giải nén, trỏ tới thư mục chứa `train/` và `test/` bằng một trong các cách:

```powershell
# PowerShell (khuyên dùng)
$env:UCI_HAR_DIR = "D:\path\to\UCI HAR Dataset"
python har_data.py

# hoặc truyền trực tiếp
python scripts\stats.py --data-dir "D:\path\to\UCI HAR Dataset"
```

## Cài đặt và chạy Tuần 1

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python har_data.py                  # kiểm tra đọc dữ liệu
python scripts\stats.py             # thống kê + Hình 1
python scripts\baseline_logreg.py   # baseline + log demo đầu tiên
```

Kết quả mẫu khi chạy baseline trên máy hiện tại (tập test gốc 2.947 mẫu):

```text
LogisticRegression accuracy=0.9606 macro_f1=0.9606
```

- Lỗi hay gặp nhất: nhầm lẫn giữa các hoạt động tĩnh **SITTING** và **STANDING** — hãy xem `results/tables/baseline_logreg_confusion_matrix.csv`.

Kết quả chạy được lưu tự động vào `results/tables/` và `results/figures/`.

## Tiến độ theo tuần

| Tuần | Nội dung | Sản phẩm cần nộp |
|---|---|---|
| 1 | Tìm hiểu HAR/FL, tải UCI HAR, thống kê | 5–7 slide, thống kê dữ liệu, log demo đầu tiên |
| 2–3 | Baseline tập trung (Logistic Regression → MLP 561-64-6) | Notebook, accuracy/macro-F1 trên test chung |
| 4–5 | FedAvg bằng PyTorch (Flower là mở rộng, không bắt buộc) | Đồ thị validation accuracy theo round, log số client |
| 6–7 | Khảo sát số round **hoặc** local epochs; tính chi phí truyền | Bảng Centralized vs FedAvg, biểu đồ, demo |
| 8 (dự phòng) | Sửa lỗi, hoàn thiện, bảo vệ | Hoàn thiện vào cuối tuần 7 |

Chi tiết phân công ngày trong Tuần 1: xem [`docs/week1-plan.md`](docs/week1-plan.md).

## Tài liệu tham khảo

1. UCI — Human Activity Recognition Using Smartphones (dataset gốc): <https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones>
2. H. B. McMahan et al., “Communication-Efficient Learning of Deep Networks from Decentralized Data”, AISTATS 2017 (FedAvg): <https://proceedings.mlr.press/v54/mcmahan17a.html>
3. P. Kairouz et al., “Advances and Open Problems in Federated Learning”, Foundations and Trends in Machine Learning, 2021: <https://arxiv.org/abs/1912.04977>
4. Flower — Get started with Flower and PyTorch: <https://flower.ai/docs/framework/tutorial-series-get-started-with-flower-pytorch.html> (mở rộng, không bắt buộc)
5. PyTorch basics: <https://pytorch.org/tutorials/beginner/basics/intro.html>

Lưu ý học thuật: không sao chép kết quả có sẵn; mọi số liệu phải tự chạy, lưu log và trích dẫn nguồn. Lưu mã nguồn, README, phiên bản thư viện, seed ngẫu nhiên và cấu hình máy theo từng lần chạy.
