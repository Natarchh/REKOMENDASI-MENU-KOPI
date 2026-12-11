"""Melatih MLP (PyTorch) untuk rekomendasi menu kopi dan menyimpan model_kopi.pth.
Jalankan: python train.py   (atau salin tiap blok ke sel Google Colab)"""
import json, os, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from mlp import build_model, CAT, NUM, MENU

RS = 42
torch.manual_seed(RS); np.random.seed(RS)

# 1. Data
df = pd.read_csv("data/Coffe_sales.csv")
df["is_weekend"] = df["Weekday"].isin(["Sat", "Sun"]).astype(int)
le = LabelEncoder().fit(MENU)
y = le.transform(df["coffee_name"])
assert list(le.classes_) == MENU

# 2. Split dan preprocessing (scaler/encoder hanya di-fit pada data latih)
tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=RS, stratify=y)
prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
                          ("num", StandardScaler(), NUM)])
Xtr = prep.fit_transform(df.iloc[tr][CAT + NUM]).astype("float32")
Xte = prep.transform(df.iloc[te][CAT + NUM]).astype("float32")
ytr, yte = y[tr], y[te]
baseline = accuracy_score(yte, DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).predict(Xte))

# 3. Model dan pelatihan (validasi 15% dari data latih, simpan bobot val_loss terendah)
model = build_model(Xtr.shape[1])
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
loss_fn = nn.CrossEntropyLoss()
Xt, yt, Xe = torch.tensor(Xtr), torch.tensor(ytr), torch.tensor(Xte)
idx = np.random.RandomState(0).permutation(len(Xt)); nv = int(len(Xt) * 0.15); vi, ti = idx[:nv], idx[nv:]
best = (1e9, None, 0); hist = {"loss": [], "val_loss": []}
for ep in range(80):
    model.train(); p = np.random.RandomState(ep).permutation(ti); tot = 0
    for i in range(0, len(p), 64):
        b = p[i:i + 64]; opt.zero_grad(); l = loss_fn(model(Xt[b]), yt[b]); l.backward(); opt.step(); tot += l.item() * len(b)
    model.eval()
    with torch.no_grad(): vl = loss_fn(model(Xt[vi]), yt[vi]).item()
    hist["loss"].append(tot / len(ti)); hist["val_loss"].append(vl)
    if vl < best[0]: best = (vl, {k: v.clone() for k, v in model.state_dict().items()}, ep + 1)
model.load_state_dict(best[1]); model.eval()

# 4. Evaluasi pada data uji
with torch.no_grad(): prob = torch.softmax(model(Xe), 1).numpy()
pred = prob.argmax(1)
acc = accuracy_score(yte, pred); f1 = f1_score(yte, pred, average="macro")
top3 = float(np.mean([yte[i] in np.argsort(-prob[i])[:3] for i in range(len(yte))]))
metrics = {"baseline": round(float(baseline), 3), "akurasi_uji": round(float(acc), 3), "f1_macro": round(float(f1), 3), "top3_akurasi": round(top3, 3), "epoch_terbaik": best[2]}
print(metrics)

# 5. Simpan model (.pth) beserta preprocessing agar aplikasi memakai transformasi yang sama
import os
os.makedirs("model", exist_ok=True)   # buat folder bila belum ada (mis. setelah clone dari GitHub)
cats = {c: list(prep.named_transformers_["cat"].categories_[i]) for i, c in enumerate(CAT)}
torch.save({"state_dict": model.state_dict(), "n_in": int(Xtr.shape[1]), "classes": MENU, "cats": cats,
            "num_mean": prep.named_transformers_["num"].mean_.tolist(), "num_scale": prep.named_transformers_["num"].scale_.tolist(),
            "metrics": metrics}, "model/model_kopi.pth")
json.dump(metrics, open("model/metrics.json", "w"), indent=1)
print("tersimpan: model/model_kopi.pth")
