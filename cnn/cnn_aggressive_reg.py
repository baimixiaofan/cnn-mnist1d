"""激进的 L2 / Dropout 正则化实验。

之前的结论：L2=1e-3 只改善概率校准，不提升准确率。现在把正则化力度加大：
    - 更强的 L2: 3e-3, 1e-2, 3e-2, 1e-1
    - MLP Dropout: 0.3 / 0.5（单独用、以及与 L2 组合）
协议与之前一致：3200 训练 / 800 验证，各 100 轮，固定随机种子。
按验证集准确率选最优配置（平局看验证损失），再在全量训练集上重训并报告测试结果。
"""

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import cnn_mnist1d_l2 as lib

BASE_DIR = lib.BASE_DIR
DEVICE = lib.DEVICE

# 固定的 3200 / 800 切分（与之前完全一致）
perm = np.random.RandomState(42).permutation(len(lib.X))
val_idx, tr_idx = perm[:800], perm[800:]
X_tr, Y_tr = lib.X[tr_idx], lib.Y[tr_idx]
X_val, Y_val = lib.X[val_idx], lib.Y[val_idx]


class CNNDropout(nn.Module):
    """在 MLP 部分加 Dropout 的同一架构。dropout=0 时与之前完全等价。"""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, stride=1)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, stride=2)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, stride=2)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.drop1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(64 * 4, 128)
        self.drop2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.drop1(x)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        return self.fc2(x)


def train_one(wd, dropout, train_x, train_y, eval_x, eval_y, epochs=100, seed=0):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=128, shuffle=True, generator=generator
    )

    model = CNNDropout(dropout).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=wd)

    history = {k: [] for k in lib.HISTORY_KEYS}
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += xb.size(0)

        train_loss = total_loss / total
        train_acc = correct / total
        ev_loss, ev_acc, prec, rec, f1 = lib.evaluate(model, eval_x, eval_y, criterion)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["eval_loss"].append(ev_loss)
        history["train_acc"].append(train_acc)
        history["eval_acc"].append(ev_acc)
        history["eval_precision"].append(prec)
        history["eval_recall"].append(rec)
        history["eval_f1"].append(f1)
        history["acc_gap"].append(train_acc - ev_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

    return model, history


def config_label(cfg):
    parts = []
    if cfg["wd"] > 0:
        parts.append(f"L2={cfg['wd']:g}")
    if cfg["dropout"] > 0:
        parts.append(f"drop={cfg['dropout']:g}")
    return " + ".join(parts) if parts else "无正则"


def plot_sweep(sweep, path):
    labels = [config_label(c) for c in sweep]
    x = np.arange(len(sweep))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, key, ylabel, color in [
        (axes[0], "val_acc", "validation accuracy", "#4C78A8"),
        (axes[1], "val_loss", "validation loss", "#F58518"),
    ]:
        values = [c[key] for c in sweep]
        ax.plot(x, values, marker="o", color=color, linewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
        ax.set_xlabel("regularization config")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=11, loc="left")
        ax.grid(alpha=0.3)

    fig.suptitle("Aggressive regularization sweep (validation set)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    configs = [
        {"wd": 1e-3, "dropout": 0.0},   # 参考：目前校准最好的
        {"wd": 3e-3, "dropout": 0.0},
        {"wd": 1e-2, "dropout": 0.0},
        {"wd": 3e-2, "dropout": 0.0},
        {"wd": 1e-1, "dropout": 0.0},
        {"wd": 0.0, "dropout": 0.5},    # 只用 Dropout
        {"wd": 1e-3, "dropout": 0.3},
        {"wd": 1e-3, "dropout": 0.5},
    ]

    sweep = []
    print(f"训练集 {len(X_tr)} 条 | 验证集 {len(X_val)} 条 | 测试集 {len(lib.X_test)} 条\n")
    for cfg in configs:
        t0 = time.time()
        _, hist = train_one(cfg["wd"], cfg["dropout"], X_tr, Y_tr, X_val, Y_val, epochs=100)
        row = {
            **cfg,
            "label": config_label(cfg),
            "val_acc": hist["eval_acc"][-1],
            "val_loss": hist["eval_loss"][-1],
            "best_val_acc": max(hist["eval_acc"]),
            "train_acc": hist["train_acc"][-1],
            "seconds": time.time() - t0,
        }
        sweep.append(row)
        print(
            f"[{row['label']:<22s}] val loss {row['val_loss']:.4f} | val acc {row['val_acc']:.4f} "
            f"| best val acc {row['best_val_acc']:.4f} | train acc {row['train_acc']:.4f} "
            f"| {row['seconds']:.1f}s"
        )

    plot_sweep(sweep, os.path.join(BASE_DIR, "aggressive_sweep.png"))

    with open(os.path.join(BASE_DIR, "aggressive_sweep.csv"), "w", encoding="utf-8") as f:
        keys = ["wd", "dropout", "val_acc", "val_loss", "best_val_acc", "train_acc"]
        f.write(",".join(keys) + "\n")
        for r in sweep:
            f.write(",".join(f"{r[k]:.6f}" for k in keys) + "\n")

    best = max(sweep, key=lambda r: (r["val_acc"], -r["val_loss"]))
    print(f"\n最优配置: {best['label']}（val acc {best['val_acc']:.4f}, val loss {best['val_loss']:.4f}）")

    print("\n用最优配置在全部 4000 条训练集上重训 ...")
    model, hist = train_one(best["wd"], best["dropout"], lib.X, lib.Y, lib.X_test, lib.Y_test)

    lib.plot_results(
        hist,
        os.path.join(BASE_DIR, "results_aggressive.png"),
        title=f"MNIST-1D CNN + aggressive reg ({best['label']})",
    )
    lib.save_history_csv(hist, os.path.join(BASE_DIR, "results_aggressive.csv"))

    print(
        f"\n最终测试集 | loss {hist['eval_loss'][-1]:.4f} | accuracy {hist['eval_acc'][-1]:.4f} "
        f"| 最佳轮次 {max(hist['eval_acc']):.4f}（第 {hist['eval_acc'].index(max(hist['eval_acc'])) + 1} 轮）"
        f"| 末轮训练准确率 {hist['train_acc'][-1]:.4f}"
    )
    print(f"对比参考: 无正则 0.8750 | L2=1e-3 0.8720（测试集）")


if __name__ == "__main__":
    main()
