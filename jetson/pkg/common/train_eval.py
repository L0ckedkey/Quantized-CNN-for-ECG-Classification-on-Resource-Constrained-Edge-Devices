import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from torch.utils.data import DataLoader, TensorDataset

from config import CLASSES
from model import ECGCNN

HP = dict(batch_size=256, lr=1e-3, weight_decay=1e-5, max_epochs=60, patience=10)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _loader(X, y, shuffle, seed=0):
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=HP["batch_size"], shuffle=shuffle, generator=g)


@torch.no_grad()
def predict(model, X):
    model.eval()
    out = []
    for xb, _ in _loader(X, np.zeros(len(X)), shuffle=False):
        out.append(model(xb.to(DEVICE)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def metrics(y_true, y_pred):
    labels = list(range(len(CLASSES)))
    present = sorted(set(y_true.tolist()))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0),
        **{f"{c}_precision": p[i] for i, c in enumerate(CLASSES)},
        **{f"{c}_recall": r[i] for i, c in enumerate(CLASSES)},
        **{f"{c}_f1": f[i] for i, c in enumerate(CLASSES)},
        **{f"{c}_support": int(s[i]) for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def augment(xb):
    n = xb.shape[0]
    w = xb[:, :, 0]
    w = w * torch.empty(n, 1, device=xb.device).uniform_(0.8, 1.2)
    w = w + torch.empty(n, 1, device=xb.device).uniform_(-0.1, 0.1)
    w = w + 0.05 * torch.randn_like(w)
    shift = int(torch.randint(-3, 4, (1,)).item())
    w = torch.roll(w, shifts=shift, dims=1)
    return torch.cat([w[:, :, None], xb[:, :, 1:]], dim=2)


def train_one(data, seed, out_dir, hp=None, aug=False, save=True):
    hp = {**HP, **(hp or {})}
    set_seed(seed)
    _, L, C = data["X_train"].shape
    model = ECGCNN(input_channels=C, num_classes=len(CLASSES), input_length=L).to(DEVICE)

    counts = np.bincount(data["y_train"], minlength=len(CLASSES)).astype(float)
    w = np.where(counts > 0, counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), 0.0)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEVICE))
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])

    train_dl = _loader(data["X_train"], data["y_train"], shuffle=True, seed=seed)
    best, best_state, wait, log = -1.0, None, 0, []
    t0 = time.time()
    for epoch in range(1, hp["max_epochs"] + 1):
        model.train()
        tot = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if aug:
                xb = augment(xb)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        val_pred = predict(model, data["X_val"])
        val_f1 = f1_score(data["y_val"], val_pred, labels=sorted(set(data["y_val"].tolist())),
                          average="macro", zero_division=0)
        log.append({"epoch": epoch, "train_loss": tot / len(data["y_train"]), "val_macro_f1": val_f1})
        if val_f1 > best:
            best, wait = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= hp["patience"]:
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)

    res = metrics(data["y_test"], predict(model, data["X_test"]))
    res.update(seed=seed, epochs_run=epoch, best_epoch=epoch - wait, best_val_macro_f1=best,
               train_time_s=train_time)
    if not save:
        return res
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_dir / f"model_seed{seed}.pth")
    pd.DataFrame(log).to_csv(out_dir / f"log_seed{seed}.csv", index=False)
    (out_dir / f"test_metrics_seed{seed}.json").write_text(json.dumps(res, indent=2))
    return res


def run(data, seeds, out_dir, title):
    rows = []
    for s in seeds:
        r = train_one(data, s, out_dir)
        print(f"  [{title}] seed {s}: acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} "
              f"bal_acc={r['balanced_accuracy']:.4f} "
              + " ".join(f"{c}-F1={r[c + '_f1']:.3f}" for c in CLASSES)
              + f" ({r['epochs_run']} ep, {r['train_time_s']:.0f}s)", flush=True)
        rows.append({k: v for k, v in r.items() if k != "confusion_matrix"})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "summary_per_seed.csv", index=False)
    return df


def describe_split(y_by_split):
    return pd.DataFrame({k: np.bincount(v, minlength=len(CLASSES)) for k, v in y_by_split.items()},
                        index=CLASSES).T
