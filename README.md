<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=220&section=header&text=HAR%20%2B%20Federated%20Learning&fontSize=42&fontColor=fff&animation=twinkle&fontAlignY=38&desc=Nhan%20dang%20hoat%20dong%20con%20nguoi%20tu%20cam%20bien%20dien%20thoai&descSize=16&descAlignY=60" width="100%" alt="HAR + Federated Learning banner" />

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=22&duration=2800&pause=900&color=36BCF7&center=true&vCenter=true&repeat=true&width=850&height=55&lines=Human+Activity+Recognition;Federated+Learning+with+FedAvg;UCI+HAR+%E2%80%94+561+features+%E2%80%94+6+activities;Logistic+Regression+baseline%3A+96.06%25+accuracy)](https://github.com/hung123-alt/har-federated-learning)

<br/>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge&logo=matplotlib&logoColor=white)
![PyTorch%20(planned)](https://img.shields.io/badge/PyTorch%20(Week%202--5)-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20HAR-2ea44f?style=for-the-badge)

<br/>

[**Tổng quan**](#-tổng-quan) · [**Kết quả hiện tại**](#-kết-quả-hiện-tại) · [**Bài toán & dữ liệu**](#-bài-toán--dữ-liệu) · [**Federated Learning**](#-federated-learning) · [**Cài đặt & chạy**](#-cài-đặt--chạy) · [**Tiến độ**](#-tiến-độ-theo-tuần) · [**Tài liệu**](#-tài-liệu-tham-khảo)

> [!NOTE]
> **Đồ án cơ sở — Đề tài 06** · GVHD: **Nguyễn Công Lượng** · Phenikaa University
>
> Nhận dạng 6 hoạt động của con người từ cảm biến điện thoại — đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng, nằm — và so sánh huấn luyện tập trung với **Federated Learning (FedAvg)** trên bộ dữ liệu **UCI HAR**.

![Tech stack](https://skillicons.dev/icons?i=python,numpy,pandas,sklearn,matplotlib,pytorch,git,github&perline=8&theme=dark)

</div>

---

## 📌 Tổng quan

| | |
|---|---|
| 🎯 **Mục tiêu** | So sánh **Centralized** vs **FedAvg** trên cùng một kiến trúc, cùng một cách đánh giá |
| 📱 **Dữ liệu** | UCI HAR — 30 người, điện thoại Samsung Galaxy S II đeo ở eo, cảm biến 50 Hz |
| 🧩 **Đặc trưng** | 561 features trích sẵn / cửa sổ 2,56 giây (128 lần đo), 2 cửa sổ kề nhau chồng lấp 50% |
| 👥 **Chia tập** | **Theo người** (subject-disjoint): 21 người train · 9 người test · không trùng người nào |
| 🧠 **Mô hình** | `Logistic Regression` (baseline) → `MLP 561-64-6` (36.358 tham số) dùng chung cho Centralized & FedAvg |
| 📏 **Chỉ số** | **Accuracy** và **Macro-F1** |

> [!IMPORTANT]
> **Quy tắc vàng:** dùng **train** để học · **validation** (tách theo người từ tập train) để chọn tham số & vẽ đường hội tụ · **test** chỉ dùng để báo cáo cuối cùng — không dùng test để chỉnh thuật toán.

### 6 hoạt động cần nhận dạng

<div align="center">

| 🚶 WALKING | ⬆️ WALKING_UPSTAIRS | ⬇️ WALKING_DOWNSTAIRS | 🪑 SITTING | 🧍 STANDING | 🛏️ LAYING |
|:---:|:---:|:---:|:---:|:---:|:---:|
| đi bộ | lên cầu thang | xuống cầu thang | ngồi | đứng | nằm |

</div>

---

## 📊 Kết quả hiện tại

<details open>
<summary><b>✅ Tuần 1 — đã chạy thật (bấm để thu gọn)</b></summary>

<br/>

| Mô hình | Accuracy (test) | Macro-F1 (test) | Ghi chú |
|---|:---:|:---:|---|
| Logistic Regression | **0.9606** | **0.9606** | Baseline tuyến tính — tập test gốc 2.947 mẫu (`results/tables/baseline_logreg_metrics.txt`) |

- Lỗi hay gặp nhất: nhầm lẫn giữa hai hoạt động tĩnh **SITTING** ↔ **STANDING** — xem `results/tables/baseline_logreg_confusion_matrix.csv`.
- Mọi số liệu đều do script tự sinh vào `results/tables/` và `results/figures/` khi chạy — không gõ tay.

<div align="center">
  <img src="results/figures/fig1_samples_by_subject_label.png" width="720" alt="Số mẫu theo subject và nhãn" />
  <br/><i>Hình 1 — Số mẫu theo subject và nhãn hoạt động (UCI HAR).</i>
</div>

</details>

<details>
<summary><b>🔜 Kế hoạch tiếp theo</b></summary>

<br/>

- [ ] **Tuần 2–3:** MLP `561-64-6` tập trung (centralized) — cùng kiến trúc sẽ dùng cho FedAvg.
- [ ] **Tuần 4–5:** FedAvg bằng PyTorch (Flower là mở rộng, không bắt buộc).
- [ ] **Tuần 6–7:** Khảo sát số round / local epochs, tính chi phí truyền, bảng so sánh Centralized vs FedAvg, demo.
- [ ] **Tuần 8 (dự phòng):** Sửa lỗi, hoàn thiện, bảo vệ.

</details>

---

## 🗃️ Bài toán & dữ liệu

<div align="center">

| Tập | Số mẫu | Số người (subject) | Ghi chú |
|---|:---:|:---:|---|
| Train | 7.352 | 21 | Dùng để học; tách validation theo người từ tập này ở các tuần sau |
| Test | 2.947 | 9 | Chỉ báo cáo cuối cùng |
| **Tổng** | **10.299** | **30** | Không có người nào xuất hiện ở cả hai tập |

</div>

- **Đầu vào:** 561 đặc trưng đã trích sẵn từ gia tốc kế và con quay hồi chuyển.
- **Đầu ra:** một trong sáu nhãn `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`.
- **Ý nghĩa của chia theo người:** kết quả trên test cho biết mô hình có dùng được cho **người mới** hay không (chứ không chỉ nhận diện lại người đã quen).
- Kiểm tra layout được thực hiện tự động trong `har_data.py`: đúng 561 cột, nhãn chuyển `1..6 → 0..5`, chặn NaN/inf, và **chặn subject trùng** giữa train/test.

---

## 🤝 Federated Learning

Mỗi người trong tập train là một **client**. Một communication round gồm bốn bước:

```mermaid
flowchart LR
    subgraph Server["🖥️ Server"]
        G["Global model"]
    end
    subgraph Clients["📱 Clients (21 người train)"]
        C1["Client 1<br/>dữ liệu riêng của mình"]
        C2["Client 2<br/>dữ liệu riêng của mình"]
        C3["⋮ thêm client"]
    end
    G -->|"1. gửi model xuống"| C1 & C2 & C3
    C1 & C2 & C3 -->|"3. gửi trọng số lên<br/>(không gửi dữ liệu gốc)"| G
    G -->|"4. FedAvg: trung bình<br/>theo số mẫu"| G
```

1. Server gửi global model xuống các client.
2. Mỗi client huấn luyện cục bộ trên dữ liệu của mình.
3. Client gửi trọng số mô hình mới về server — **không gửi dữ liệu gốc**.
4. Server tính trung bình trọng số theo số mẫu của từng client (FedAvg) để tạo global model mới.

**Công thức FedAvg** (trọng số theo số mẫu):

$$w \leftarrow \sum_k \frac{n_k}{n}\, w_k$$

trong đó `n_k` là số mẫu của client `k`, `n` là tổng số mẫu của các client tham gia.

> Ví dụ tính tay: client 1 có 100 mẫu với trọng số 0,2; client 2 có 300 mẫu với trọng số 0,6 → `(100 × 0,2 + 300 × 0,6) / 400 = 0,5`. Nếu chia đều thì chỉ được 0,4, vì cách đó bỏ qua việc client 2 có nhiều dữ liệu hơn.

### ⚠️ Ba lưu ý học thuật quan trọng

> [!WARNING]
> **Non-IID:** dữ liệu của các client không cùng phân bố — mỗi người có dáng đi khác nhau và số mẫu theo hoạt động khác nhau — nên FedAvg có thể hội tụ chậm hơn so với huấn luyện tập trung.

> [!CAUTION]
> **Riêng tư:** dữ liệu gốc không rời client trong quy trình FL, nhưng FL **không tự bảo đảm riêng tư tuyệt đối**. Không viết “bảo mật tuyệt đối” trong báo cáo/slide.

> [!TIP]
> **Chi phí truyền:** một lần tải lên hoặc xuống mô hình MLP `561-64-6` (36.358 tham số, float32) tốn khoảng `36.358 × 4 = 145.432 byte`. Với 21 client, mỗi round (tải xuống + tải lên đầy đủ) tốn khoảng `8 × 36.358 × 21 ≈ 6,1 MB` (không kể overhead).

### Mô hình dùng chung (để so sánh công bằng)

- `Logistic Regression` — baseline tuyến tính để kiểm tra dữ liệu có đọc đúng không.
- `MLP 561-64-6` — 561 đầu vào, 64 nút ẩn với ReLU, 6 đầu ra; tổng **36.358 tham số**. Đây là mô hình dùng chung cho cả Centralized lẫn FedAvg.

---

## 🚀 Cài đặt & chạy

Bộ dữ liệu không nằm trong repo (file lớn) — tải từ UCI: <https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones>

Sau khi giải nén, trỏ tới thư mục chứa `train/` và `test/` bằng biến môi trường:

```powershell
# PowerShell (khuyên dùng)
$env:UCI_HAR_DIR = "D:\path\to\UCI HAR Dataset"
python har_data.py

# hoặc truyền trực tiếp
python scripts\stats.py --data-dir "D:\path\to\UCI HAR Dataset"
```

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python har_data.py                  # kiểm tra đọc dữ liệu
python scripts\stats.py             # thống kê + Hình 1
python scripts\baseline_logreg.py   # baseline + log demo đầu tiên
python tests\test_har_data.py       # kiểm thử bộ đọc dữ liệu
```

Kết quả mẫu khi chạy baseline trên máy hiện tại (tập test gốc 2.947 mẫu):

```text
LogisticRegression accuracy=0.9606 macro_f1=0.9606
```

Kết quả chạy được lưu tự động vào `results/tables/` và `results/figures/`.

<details>
<summary><b>🗂️ Cấu trúc repo</b></summary>

<br/>

```text
har_data.py                 Đọc UCI HAR, kiểm tra layout, chuyển nhãn 1..6 -> 0..5
scripts/
  stats.py                  Thống kê theo subject và nhãn (Tuần 1, Người A)
  baseline_logreg.py        Baseline Logistic Regression + confusion matrix (Người B)
docs/
  week1-plan.md             Kế hoạch tuần 1 theo ngày, phân công A/B/C
  theory-checklist.md       Danh sách ý phải tự giải thích được (dùng để tự luyện vấn đáp)
  code-review.md            Review code & quy tắc module Tuần 2-3
results/
  figures/                  Biểu đồ PNG đưa vào slide
  tables/                   Bảng CSV + metrics của các lần chạy
tests/                      Kiểm thử nhỏ cho bộ đọc dữ liệu (unittest, không cần pytest)
notebooks/                  Notebook khám phá (tuỳ chọn)
```

</details>

---

## 🗓️ Tiến độ theo tuần

<div align="center">

| Tuần | Nội dung | Sản phẩm cần nộp |
|:---:|---|---|
| 1 | Tìm hiểu HAR/FL, tải UCI HAR, thống kê | 5–7 slide, thống kê dữ liệu, log demo đầu tiên |
| 2–3 | Baseline tập trung (Logistic Regression → MLP 561-64-6) | Notebook, accuracy/macro-F1 trên test chung |
| 4–5 | FedAvg bằng PyTorch (Flower là mở rộng, không bắt buộc) | Đồ thị validation accuracy theo round, log số client |
| 6–7 | Khảo sát số round **hoặc** local epochs; tính chi phí truyền | Bảng Centralized vs FedAvg, biểu đồ, demo |
| 8 (dự phòng) | Sửa lỗi, hoàn thiện, bảo vệ | Hoàn thiện vào cuối tuần 7 |

</div>

Chi tiết phân công ngày trong Tuần 1: xem [`docs/week1-plan.md`](docs/week1-plan.md).

---

## 📚 Tài liệu tham khảo

1. UCI — Human Activity Recognition Using Smartphones (dataset gốc): <https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones>
2. H. B. McMahan et al., “Communication-Efficient Learning of Deep Networks from Decentralized Data”, AISTATS 2017 (FedAvg): <https://proceedings.mlr.press/v54/mcmahan17a.html>
3. P. Kairouz et al., “Advances and Open Problems in Federated Learning”, Foundations and Trends in Machine Learning, 2021: <https://arxiv.org/abs/1912.04977>
4. Flower — Get started with Flower and PyTorch: <https://flower.ai/docs/framework/tutorial-series-get-started-with-flower-pytorch.html> (mở rộng, không bắt buộc)
5. PyTorch basics: <https://pytorch.org/tutorials/beginner/basics/intro.html>

> [!NOTE]
> **Lưu ý học thuật:** không sao chép kết quả có sẵn; mọi số liệu phải tự chạy, lưu log và trích dẫn nguồn. Lưu mã nguồn, README, phiên bản thư viện, seed ngẫu nhiên và cấu hình máy theo từng lần chạy.

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=120&section=footer&animation=twinkle&fontColor=fff" width="100%" alt="Footer" />

**Human Activity Recognition with Federated Learning** · Đề tài 06 · Phenikaa University

*Dữ liệu: UCI HAR Dataset — Anguita et al., 2013. Mã nguồn trong repo này phục vụ mục đích học tập của đồ án.*

</div>
