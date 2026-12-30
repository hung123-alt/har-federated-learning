# Kế hoạch Tuần 1 — HAR với Federated Learning

Mục tiêu cuối Tuần 1: nộp **5–7 slide** gồm bài toán, dataset, 2–3 tài liệu đã đọc, thống kê dữ liệu theo người và nhãn, cùng ảnh/log demo đầu tiên.

## Phân công

| Vai trò | Phụ trách | Slide | Bàn giao |
|---|---|---|---|
| Người A | Dữ liệu và thống kê | 2, 3 | Code thống kê, biểu đồ PNG, bảng CSV |
| Người B | Repo, code và demo | 6, 7 | Repo, README, log chạy thử |
| Người C | Lý thuyết FL, ghép slide | 1, 4, 5 | File slide hoàn chỉnh |

Cả ba người làm xong phần kiến thức chung (§2 trong tài liệu hướng dẫn) trước, sau đó mỗi người theo phần của mình.

## Lịch 7 ngày

| Ngày | Cả nhóm | Người A | Người B | Người C |
|---|---|---|---|---|
| 1 | Họp 30 phút, chốt vai trò, cài môi trường | Đọc mô tả UCI HAR | Tạo repo | Tạo file slide chung |
| 2 | Chạy được `har_data.py` | Kiểm tra dữ liệu | Đẩy `har_data.py` lên repo | Đọc FedAvg [2] |
| 3 | Tự học lý thuyết | Viết `stats.py` | Lưu log, viết README | Đọc tổng quan FL [3] |
| 4 | Tính tay ví dụ FedAvg | Vẽ Hình 1 | Đọc hiểu code FedAvg | Vẽ sơ đồ, viết slide 4 |
| 5 | Gửi phần của mình | Gửi slide 2, 3 | Gửi slide 6, 7 | Ghép slide |
| 6 | Họp, giảng lại cho nhau, tập nói | Sửa theo góp ý | Sửa theo góp ý | Sửa theo góp ý |
| 7 | Kiểm tra lần cuối và nộp | Soát số liệu | Soát code | Nộp slide |

## Ánh xạ sang repo này

- Người A: `scripts/stats.py` → `results/figures/fig1_samples_by_subject_label.png`, `results/tables/counts_by_subject_label.csv`.
- Người B: `har_data.py`, `scripts/baseline_logreg.py`, README → `results/tables/baseline_logreg_metrics.txt` (log demo đầu tiên).
- Người C: `docs/theory-checklist.md` → nội dung slide 1, 4, 5.

## Phương thức bổ sung đã thêm vào kế hoạch gốc

Kế hoạch gốc của nhóm là tốt; dưới đây là các điểm mình đề xuất thêm để giảm rủi ro (đã áp dụng trong repo):

1. **Data contract ngay từ ngày 2.** `har_data.py` tự kiểm tra: đúng 561 cột, đủ 6 nhãn sau khi chuyển 0–5, số hàng của X/y/subject khớp nhau, và **không có subject nào trùng giữa train và test**. Nhờ vậy lỗi dữ liệu bị chặn sớm thay vì lộ ra lúc vẽ biểu đồ.
2. **Một nguồn sự thật cho số liệu.** Mọi con số đưa vào slide phải lấy từ CSV trong `results/tables/` do script sinh ra, không gõ tay. Người A soát số liệu = mở lại đúng các file này.
3. **Log demo phải tái lập được.** Mỗi lần chạy lưu kèm: phiên bản thư viện (`requirements.txt`), seed ngẫu nhiên, và tham số (ví dụ `--max-iter`). Đây cũng là yêu cầu chung của giảng viên.
4. **Baseline trước khi FedAvg.** Chạy Logistic Regression xong mới viết MLP/FedAvg. Nếu FedAvg lỗi, nhóm vẫn có kết quả Tuần 1–3 để nộp.
5. **Vẽ Hình 1 từ dữ liệu thật của train.** Biểu đồ stacked bar theo subject vừa là sản phẩm Tuần 1, vừa chứng minh dữ liệu là non-IID (mỗi người phân bố hoạt động khác nhau) — dùng thẳng cho slide 3 và làm động lực cho phần FL ở slide 4–5.

## Checklist nộp cuối Tuần 1

- [ ] 5–7 slide hoàn chỉnh (Người C ghép, cả nhóm soát)
- [ ] Slide 2–3 có Hình 1 + bảng thống kê lấy từ `results/`
- [ ] Slide 4 có sơ đồ FedAvg 4 bước và ví dụ tính tay (100 mẫu/0,2 và 300 mẫu/0,6 → 0,5)
- [ ] Slide 5 giải thích được non-IID và giới hạn riêng tư (không viết “bảo mật tuyệt đối”)
- [ ] Slide 6–7 có repo, README và log demo (`baseline_logreg_metrics.txt`)
- [ ] Mỗi thành viên tự giải thích được checklist ở `docs/theory-checklist.md` mà không nhìn tài liệu
