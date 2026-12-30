from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from har_data import load

NAMES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
         "SITTING", "STANDING", "LAYING"]
Path("figures").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)

X, y, s = load("train")
Xt, yt, st = load("test")
print("Train:", X.shape, "| Test:", Xt.shape)
print("NaN:", int(np.isnan(X).sum() + np.isnan(Xt).sum()))
print("Min/max train:", X.min(), X.max())
print("So nguoi train/test:", len(np.unique(s)), len(np.unique(st)))
print("Nguoi trung nhau:", set(s) & set(st))

# So mau theo nhan
for name, a in [("train", y), ("test", yt)]:
    c = np.bincount(a, minlength=6)
    for n, v in zip(NAMES, c):
        print(f"{name:5s} {n:20s} {v:5d} {100 * v / len(a):5.1f}%")

# Bang nguoi x hoat dong
users = np.unique(s)
table = np.array([np.bincount(y[s == u], minlength=6) for u in users])
assert table.sum() == len(y)
total = table.sum(axis=1)
print("Mau/nguoi: min", total.min(), "max", total.max(),
      "trung binh", round(total.mean(), 1))
np.savetxt("logs/samples_per_user.csv",
           np.column_stack([users, table, total]), fmt="%d", delimiter=",",
           header="subject," + ",".join(NAMES) + ",total", comments="")

# Hinh 1: stacked bar
fig, ax = plt.subplots(figsize=(11, 5))
bottom = np.zeros(len(users))
for k, n in enumerate(NAMES):
    ax.bar([str(u) for u in users], table[:, k], bottom=bottom, label=n)
    bottom += table[:, k]
ax.set_xlabel("Người (client)")
ax.set_ylabel("Số mẫu")
ax.set_title("Số mẫu từng hoạt động theo client (tập train)")
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
fig.tight_layout()
fig.savefig("figures/hinh1_samples_per_client.png", dpi=200)