"""基础 CNN + L2 正则化（Adam weight_decay），并搜索最优正则化系数。

流程:
    1. 从 4000 条训练数据中切出 800 条作为验证集（固定随机种子）
    2. 在验证集上比较若干 weight_decay 取值，训练相同的 100 轮
    3. 按验证集准确率选出最优 λ（平局时看验证损失）
    4. 用最优 λ 在全部 4000 条训练数据上重新训练，在测试集上报告结果
    5. 保存: l2_sweep.png / l2_sweep.csv / results_l2.png / results_l2.csv

说明: 在 PyTorch 中，Adam(weight_decay=λ) 就是把 λ/2 * ||w||^2 的梯度加进反向传播，
这正是经典的 L2 正则化（区别于 AdamW 的解耦式权重衰减）。
"""

import csv
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")  # 无界面环境下保存图片
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(os.path.dirname(BASE_DIR), "dataset", "mnist1d_data.pkl")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

HISTORY_KEYS = [
    "epoch", "train_loss", "eval_loss", "train_acc", "eval_acc",
    "eval_precision", "eval_recall", "eval_f1", "acc_gap", "lr",
]

# ------------------------- 1. 读取数据 -------------------------
with open(DATA_PATH, "rb") as f:
    data = pickle.load(f)

x, y = data["x"], data["y"]
x_test, y_test = data["x_test"], data["y_test"]

X = torch.tensor(x, dtype=torch.float32).unsqueeze(1)        # (N, 1, 40)
Y = torch.tensor(y, dtype=torch.long)
X_test = torch.tensor(x_test, dtype=torch.float32).unsqueeze(1)
Y_test = torch.tensor(y_test, dtype=torch.long)


# ------------------------- 2. 网络（与之前相同） -------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, stride=1)   # 40 -> 38
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, stride=2)  # 38 -> 18
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, stride=2)  # 18 -> 8
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)        # 8 -> 4
        self.fc1 = nn.Linear(64 * 4, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)  # logits


# ------------------------- 3. 评估 / 绘图工具 -------------------------
def macro_prf(y_true, y_pred, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)

    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(tp), where=(precision + recall) > 0,
    )
    return precision.mean(), recall.mean(), f1.mean()


@torch.no_grad()
def evaluate(model, x, y, criterion):
    model.eval()
    logits = model(x.to(DEVICE))
    loss = criterion(logits, y.to(DEVICE)).item()

    pred = logits.argmax(dim=1).cpu().numpy()
    y_true = y.numpy()
    acc = float((pred == y_true).mean())
    precision, recall, f1 = macro_prf(y_true, pred)
    return loss, acc, precision, recall, f1


def smooth_curve(values, factor=0.6):
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = out[i - 1] * factor + values[i] * (1 - factor)
    return out


def plot_results(history, out_path, title, eval_name="test"):
    epochs = history["epoch"]
    panels = [
        ("train/loss", history["train_loss"], "#4C78A8"),
        (f"{eval_name}/loss", history["eval_loss"], "#F58518"),
        ("train/accuracy", history["train_acc"], "#54A24B"),
        (f"{eval_name}/accuracy", history["eval_acc"], "#E45756"),
        (f"{eval_name}/precision", history["eval_precision"], "#72B7B2"),
        (f"{eval_name}/recall", history["eval_recall"], "#B279A2"),
        (f"{eval_name}/F1", history["eval_f1"], "#EECA3B"),
        ("train-test accuracy gap", history["acc_gap"], "#9D755D"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, (name, values, color) in zip(axes.ravel(), panels):
        raw = np.asarray(values, dtype=float)
        ax.plot(epochs, raw, color=color, alpha=0.25, linewidth=1)
        ax.plot(epochs, smooth_curve(raw), color=color, linewidth=2)
        ax.set_title(name, fontsize=11, loc="left")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.margins(x=0.01)

    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_history_csv(history, out_path, eval_name="test"):
    keys = [
        "epoch", "train_loss", "eval_loss", "train_acc", "eval_acc",
        "eval_precision", "eval_recall", "eval_f1", "acc_gap", "lr",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for i in range(len(history["epoch"])):
            f.write(",".join(f"{history[k][i]:.6f}" for k in keys) + "\n")


def plot_sweep(sweep, out_path):
    """验证集指标随 L2 系数的变化。"""
    labels = ["0" if r["weight_decay"] == 0 else f"{r['weight_decay']:g}" for r in sweep]
    x = np.arange(len(sweep))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panels = [
        (axes[0], "val_acc", "validation accuracy", "#4C78A8"),
        (axes[1], "val_loss", "validation loss", "#F58518"),
    ]
    for ax, key, ylabel, color in panels:
        values = [r[key] for r in sweep]
        ax.plot(x, values, marker="o", color=color, linewidth=2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel("weight_decay (L2 strength)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=11, loc="left")
        ax.grid(alpha=0.3)

    fig.suptitle("L2 regularization sweep (validation set)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_sweep_csv(sweep, out_path):
    keys = ["weight_decay", "val_loss", "val_acc", "best_val_acc", "val_f1", "seconds"]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in sweep:
            f.write(",".join(f"{r[k]:.6f}" for k in keys) + "\n")


# ------------------------- 4. 训练一个模型 -------------------------
def train_one(weight_decay, train_x, train_y, eval_x, eval_y, epochs=100, seed=0):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=128, shuffle=True, generator=generator
    )

    model = CNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=weight_decay)

    history = {k: [] for k in HISTORY_KEYS}
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)   # 交叉熵 +（由优化器施加的）L2 惩罚
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += xb.size(0)

        train_loss = total_loss / total
        train_acc = correct / total
        ev_loss, ev_acc, prec, rec, f1 = evaluate(model, eval_x, eval_y, criterion)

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


# ------------------------- 5. 主流程 -------------------------
def main():
    np.random.seed(0)
    torch.manual_seed(0)

    # 从训练集切出验证集（测试集完全不参与选参）
    n = len(X)
    n_val = 800
    perm = np.random.RandomState(42).permutation(n)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr, Y_tr = X[tr_idx], Y[tr_idx]
    X_val, Y_val = X[val_idx], Y[val_idx]
    print(f"训练集 {len(X_tr)} 条 | 验证集 {len(X_val)} 条 | 测试集 {len(X_test)} 条")
    print(f"运行设备: {DEVICE}\n")

    weight_decays = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]
    sweep = []
    print("========== 第 1 步：搜索 L2 系数（各自训练 100 轮） ==========")
    for wd in weight_decays:
        t0 = time.time()
        _, hist = train_one(wd, X_tr, Y_tr, X_val, Y_val, epochs=100)
        row = {
            "weight_decay": wd,
            "val_loss": hist["eval_loss"][-1],
            "val_acc": hist["eval_acc"][-1],
            "best_val_acc": max(hist["eval_acc"]),
            "val_f1": hist["eval_f1"][-1],
            "seconds": time.time() - t0,
        }
        sweep.append(row)
        print(
            f"[L2 搜索] λ={wd:<8g} | val loss {row['val_loss']:.4f} "
            f"| val acc {row['val_acc']:.4f} | 最佳 val acc {row['best_val_acc']:.4f} "
            f"| {row['seconds']:.1f}s"
        )

    plot_sweep(sweep, os.path.join(BASE_DIR, "l2_sweep.png"))
    save_sweep_csv(sweep, os.path.join(BASE_DIR, "l2_sweep.csv"))

    best = max(sweep, key=lambda r: (r["val_acc"], -r["val_loss"]))
    print(f"\n最优 λ = {best['weight_decay']:g}（验证集准确率 {best['val_acc']:.4f}）")

    # ------------------- 第 2 步：用最优 λ 全量重新训练 -------------------
    print("\n========== 第 2 步：用最优 λ 在全部训练集上重新训练 ==========")
    model, hist = train_one(best["weight_decay"], X, Y, X_test, Y_test, epochs=100)

    plot_results(
        hist,
        os.path.join(BASE_DIR, "results_l2.png"),
        title=f"MNIST-1D CNN + L2 (weight_decay={best['weight_decay']:g})",
    )
    save_history_csv(hist, os.path.join(BASE_DIR, "results_l2.csv"))

    final_acc = hist["eval_acc"][-1]
    final_loss = hist["eval_loss"][-1]
    best_epoch = int(np.argmax(hist["eval_acc"])) + 1
    print(f"\n最终测试集 | loss {final_loss:.4f} | accuracy {final_acc:.4f} "
          f"（最佳测试轮次: 第 {best_epoch} 轮, {max(hist['eval_acc']):.4f}）")

    # 与无 L2 的旧结果对比（如果 results.csv 存在）
    baseline_csv = os.path.join(BASE_DIR, "results.csv")
    if os.path.exists(baseline_csv):
        with open(baseline_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        baseline_acc = float(rows[-1]["test_acc"])
        print(f"对比: 无 L2 的 baseline 测试准确率 {baseline_acc:.4f} "
              f"→ 加 L2 后 {final_acc:.4f}")

    print(f"\n搜索图已保存: {os.path.join(BASE_DIR, 'l2_sweep.png')}")
    print(f"训练结果图已保存: {os.path.join(BASE_DIR, 'results_l2.png')}")

    # 打印几条测试样本的 softmax 输出
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(X_test.to(DEVICE)), dim=1)
        pred = probs.argmax(dim=1).cpu()

    print("\n前 5 条测试样本的 softmax 输出:")
    for i in range(5):
        p = probs[i].cpu().numpy()
        print(
            f"样本 {i}: 预测={pred[i].item()}  真实={Y_test[i].item()}  "
            f"预测概率={p[pred[i].item()]:.4f}"
        )


if __name__ == "__main__":
    main()
