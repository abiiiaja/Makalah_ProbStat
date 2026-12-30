import numpy as np
import pandas as pd
from scipy import stats

# Pemfilteran dan pengubahan format data
df = pd.read_csv("tinggi-muka-air-(tma)-pada-sungai-komponen-data.csv")
df["tgl"] = pd.to_datetime(
    dict(year=df.periode_data, month=df.bulan, day=df.tanggal))
pos = {"BENDUNG KATULAMPA": "X1",
       "PS. DEPOK": "X2",
       "PA. MANGGARAI": "Y"}
data = (df[df.nama_objek.isin(pos)]
        .pivot(index="tgl", columns="nama_objek", values="tma")
        .rename(columns=pos)[["X1", "X2", "Y"]])
print(data.shape)


# Pembersihan data
# Pembersihan data pertama: nilai tinggi muka air: 0 cm
data = data.replace(0, np.nan)
print("Hari tidak tercatat tahap pertama:", data.isna().any(axis=1).sum())
ada = data.dropna()

# Pembersihan data kedua: skor-z pada selisih antarpos: z = (d - rata2) / s
selisih = pd.DataFrame({"X2-X1": ada["X2"] - ada["X1"],
                        "Y-X1": ada["Y"] - ada["X1"],
                        "Y-X2": ada["Y"] - ada["X2"]})
z = (selisih - selisih.mean()) / selisih.std(ddof=1)
kandidat = ada[(z.abs() > 3).any(axis=1)].join(z.round(2).add_prefix("z "))
print("Kandidat |z| > 3:"); print(kandidat)

# 9 Mei & 12 Mei data pencilan (outlier)
anomali = ["2025-05-09", "2025-05-12"]
bersih = ada.drop(pd.to_datetime(anomali))
n = len(bersih)
print("Hari yang dianalisis setelah proses pembersihan data:", n)

# Korelasi Pearson dan uji t
def pearson(x, y):
    n = len(x)
    atas = n*(x*y).sum() - x.sum()*y.sum()
    bawah = np.sqrt((n*(x**2).sum() - x.sum()**2) *
                    (n*(y**2).sum() - y.sum()**2))
    return atas / bawah

Y = bersih.Y
print(bersih.describe().round(1))
for k in ["X1", "X2"]:
    r = pearson(bersih[k], Y)
    t = r * np.sqrt(n-2) / np.sqrt(1 - r**2)
    p = 2 * stats.t.sf(abs(t), n-2)
    print(k, f"r={r:.4f} t={t:.2f} p={p:.2e}")
print("r(X1,X2) =", round(pearson(bersih.X1, bersih.X2), 4))

# Regresi sederhana, berganda, dan VIF
sst = ((Y - Y.mean())**2).sum()

def sederhana(x):
    b1 = ((n*(x*Y).sum() - x.sum()*Y.sum())
          / (n*(x**2).sum() - x.sum()**2))
    b0 = Y.mean() - b1 * x.mean()
    sse = ((Y - b0 - b1*x)**2).sum()
    return b0, b1, 1 - sse/sst, 1 - (sse/(n-2))/(sst/(n-1))

for k in ["X1", "X2"]:
    print(k, "b0=%.2f b1=%.4f R2=%.4f adjR2=%.4f"
          % sederhana(bersih[k]))

A = np.column_stack([np.ones(n), bersih.X1, bersih.X2])
b = np.linalg.lstsq(A, Y, rcond=None)[0]
sse = ((Y - A @ b)**2).sum()
print("Berganda b =", np.round(b, 4).tolist())
print("R2=%.4f adjR2=%.4f" % (1 - sse/sst,
      1 - (sse/(n-3))/(sst/(n-1))))
se = np.sqrt(sse/(n-3) * np.diag(np.linalg.inv(A.T @ A)))
pk = 2 * stats.t.sf(abs(b/se), n-3)
print("p koefisien:", [f"{v:.4g}" for v in pk])
r12 = pearson(bersih.X1, bersih.X2)
print("VIF =", round(1/(1 - r12**2), 3))

# Residual, interval prediksi, dan validasi
x = bersih.X2
b0, b1, *_ = sederhana(x)
res = Y - (b0 + b1*x)
mse = (res**2).sum() / (n-2)
sxx = ((x - x.mean())**2).sum()
print("Rata-rata residual=%.4f  s=%.2f cm  Shapiro p=%.2e"
      % (res.mean(), np.sqrt(mse), stats.shapiro(res)[1]))
x0 = 200
y0 = b0 + b1*x0
h = stats.t.ppf(0.975, n-2) * np.sqrt(
    mse * (1 + 1/n + (x0 - x.mean())**2 / sxx))
print(f"x0={x0}: y0={y0:.1f}, PI 95% = [{y0-h:.1f}, {y0+h:.1f}]")
lr = stats.linregress(x, Y)      # validasi dengan SciPy
print("SciPy:", round(lr.intercept, 4), round(lr.slope, 4),
      round(lr.rvalue**2, 4))

# Diagram pencar dan selisih prediksi
import matplotlib.pyplot as plt
b1, b0 = np.polyfit(bersih["X2"], bersih["Y"], 1)
xs = np.array([bersih["X2"].min(), bersih["X2"].max()])
selisih_pred = bersih["Y"] - (b0 + b1 * bersih["X2"])

plt.figure(figsize=(5, 3.5))
plt.scatter(bersih["X2"], bersih["Y"], s=8, alpha=.6)
plt.plot(xs, b0 + b1 * xs, "r")
plt.xlabel("TMA Depok (cm)"); plt.ylabel("TMA Manggarai (cm)")
plt.tight_layout(); plt.savefig("gambar_7.png", dpi=200)

plt.figure(figsize=(5, 3.5))
plt.scatter(b0 + b1 * bersih["X2"], selisih_pred, s=8, alpha=.6)
plt.axhline(0, color="r")
plt.xlabel("TMA Manggarai prediksi (cm)"); plt.ylabel("Selisih (cm)")
plt.tight_layout(); plt.savefig("gambar_8.png", dpi=200)