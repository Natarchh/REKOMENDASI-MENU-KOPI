"""Memuat model_kopi.pth dan menghasilkan rekomendasi Top-3."""
import numpy as np, torch
from mlp import build_model, CAT, NUM

HARI = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load(path="model/model_kopi.pth"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_model(ck["n_in"]); m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck


def time_of_day(h):
    # batas mengikuti data: Morning 6-11, Afternoon 12-16, Night 17-22
    return "Morning" if h < 12 else ("Afternoon" if h < 17 else "Night")


def encode(ck, hour, weekday, month, cash):
    feats = {"cash_type": cash, "Time_of_Day": time_of_day(hour), "Weekday": weekday, "Month_name": month}
    vec = []
    for c in CAT:
        vec += [1.0 if v == feats[c] else 0.0 for v in ck["cats"][c]]   # one-hot (kategori tak dikenal = nol semua)
    nums = [hour, 1 if weekday in ("Sat", "Sun") else 0]
    vec += [(x - m) / s for x, m, s in zip(nums, ck["num_mean"], ck["num_scale"])]
    return np.array(vec, dtype="float32")


def recommend(model, ck, hour, weekday, month, cash, k=3):
    x = torch.tensor(encode(ck, hour, weekday, month, cash)).unsqueeze(0)
    with torch.no_grad(): p = torch.softmax(model(x), 1).numpy()[0]
    order = np.argsort(-p)[:k]
    return [(ck["classes"][i], float(p[i])) for i in order]
