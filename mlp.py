"""Definisi model MLP dan preprocessing (dipakai oleh training dan aplikasi)."""
import torch.nn as nn

MENU = ["Americano", "Americano with Milk", "Cappuccino", "Cocoa", "Cortado", "Espresso", "Hot Chocolate", "Latte"]
CAT = ["cash_type", "Time_of_Day", "Weekday", "Month_name"]
NUM = ["hour_of_day", "is_weekend"]
HIDDEN = [64, 32]
DROPOUT = 0.3


def build_model(n_in, n_out=len(MENU), hidden=HIDDEN, dropout=DROPOUT):
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)
