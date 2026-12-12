"""基础 CNN 分类 MNIST-1D —— PyTorch 实现

网络结构（按你的要求，卷积核改为 3）:
    输入 (batch, 1, 40)                      # 每条样本是长度 40 的一维序列
    Conv1d(1  -> 16, kernel=3, stride=1)     # 第 1 层卷积，长度 40 -> 38
    ReLU
    Conv1d(16 -> 32, kernel=3, stride=2)     # 第 2 层卷积，长度 38 -> 18
    ReLU
    Conv1d(32 -> 64, kernel=3, stride=2)     # 第 3 层卷积，长度 18 -> 8
    ReLU
    MaxPool1d(kernel=2, stride=2)            # 唯一一次池化，长度 8 -> 4
    Flatten                                  # 64 x 4 = 256
    Linear(256 -> 128) + ReLU                # MLP 隐藏层
    Linear(128 -> 10)                        # 10 类 logits
    Softmax                                  # 输出类别概率（训练时由 CrossEntropyLoss 内部完成）

一维卷积输出长度公式: out = floor((L - kernel) / stride) + 1

训练结束后会保存 YOLO 风格的训练结果图 results.png 和指标表 results.csv。
"""

import os
import pickle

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

# ------------------------- 1. 读取数据 -------------------------
with open(DATA_PATH, "rb") as f:
    data = pickle.load(f)

x, y = data["x"], data["y"]              # (4000, 40), (4000,)
x_test, y_test = data["x_test"], data["y_test"]  # (1000, 40), (1000,)

# (N, 40) -> (N, 1, 40)，Conv1d 要求输入形状为 (batch, 通道数, 长度)
X = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
Y = torch.tensor(y, dtype=torch.long)
X_test = torch.tensor(x_test, dtype=torch.float32).unsqueeze(1)
Y_test = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(TensorDataset(X, Y), batch_size=128, shuffle=True)

# ------------------------- 2. 定义网络 -------------------------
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

    @torch.no_grad()
    def predict_proba(self, x):
        """softmax 层：把 logits 变成 10 类概率。"""
        return F.softmax(self.forward(x), dim=1)


# ------------------------- 3. 评估与绘图工具 -------------------------
def macro_prf(y_true, y_pred, n_classes=10):
    """按类别计算 precision / recall / F1，再取宏平均。"""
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
def evaluate(model, x, y, criterion, device):
    """在给定数据集上计算 loss、accuracy 和宏平均 P/R/F1。"""
    model.eval()
    logits = model(x.to(device))
    loss = criterion(logits, y.to(device)).item()

    pred = logits.argmax(dim=1).cpu().numpy()
    y_true = y.numpy()
    acc = float((pred == y_true).mean())
    precision, recall, f1 = macro_prf(y_true, pred)
    return loss, acc, precision, recall, f1


def smooth_curve(values, factor=0.6):
    """指数滑动平均，模仿 YOLO results.png 里的平滑曲线。"""
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = out[i - 1] * factor + values[i] * (1 - factor)
    return out


def plot_results(history, out_path):
    """绘制 YOLO 风格训练结果图：2 行 4 列小图，每格一条平滑曲线。"""
    epochs = history["epoch"]
    panels = [
        ("train/loss", history["train_loss"], "#4C78A8"),
        ("test/loss", history["test_loss"], "#F58518"),
        ("train/accuracy", history["train_acc"], "#54A24B"),
        ("test/accuracy", history["test_acc"], "#E45756"),
        ("test/precision", history["test_precision"], "#72B7B2"),
        ("test/recall", history["test_recall"], "#B279A2"),
        ("test/F1", history["test_f1"], "#EECA3B"),
        ("train-test accuracy gap", history["acc_gap"], "#9D755D"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))

    for ax, (title, values, color) in zip(axes.ravel(), panels):
        raw = np.asarray(values, dtype=float)
        ax.plot(epochs, raw, color=color, alpha=0.25, linewidth=1)    # 原始曲线
        ax.plot(epochs, smooth_curve(raw), color=color, linewidth=2)  # 平滑曲线
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.margins(x=0.01)

    fig.suptitle("MNIST-1D CNN training results", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_csv(history, out_path):
    """保存逐轮指标表，对应 YOLO 训练输出的 results.csv。"""
    keys = [
        "epoch", "train_loss", "test_loss", "train_acc", "test_acc",
        "test_precision", "test_recall", "test_f1", "acc_gap", "lr",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for i in range(len(history["epoch"])):
            f.write(",".join(f"{history[k][i]:.6f}" for k in keys) + "\n")


# ------------------------- 4. 训练（含反向传播） -------------------------
def main():
    torch.manual_seed(0)
    np.random.seed(0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CNN().to(device)
    print(model)
    print(f"\n运行设备: {device}")
    print(f"可训练参数总数: {sum(p.numel() for p in model.parameters()):,}\n")

    # CrossEntropyLoss = log_softmax + NLLLoss，等价于先做 softmax 再算负对数似然
    criterion = nn.CrossEntropyLoss()
    # Adam 优化器负责根据反向传播得到的梯度更新参数
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    history = {
        k: []
        for k in [
            "epoch", "train_loss", "test_loss", "train_acc", "test_acc",
            "test_precision", "test_recall", "test_f1", "acc_gap", "lr",
        ]
    }

    EPOCHS = 100
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)

            optimizer.zero_grad()          # 清空上一轮梯度
            logits = model(xb)             # 前向传播
            loss = criterion(logits, yb)   # 交叉熵损失（内部含 softmax）
            loss.backward()                # 反向传播，计算各参数梯度
            optimizer.step()               # 更新参数

            total_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += xb.size(0)

        # 每轮结束后在测试集上评估一次，记录到 history
        train_loss = total_loss / total
        train_acc = correct / total
        test_loss, test_acc, prec, rec, f1 = evaluate(
            model, X_test, Y_test, criterion, device
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)
        history["test_precision"].append(prec)
        history["test_recall"].append(rec)
        history["test_f1"].append(f1)
        history["acc_gap"].append(train_acc - test_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch {epoch:3d} | train loss {train_loss:.4f} "
                f"| train acc {train_acc:.4f} | test acc {test_acc:.4f}"
            )

    # ------------------------- 5. 输出结果 -------------------------
    plot_results(history, os.path.join(BASE_DIR, "results.png"))
    save_csv(history, os.path.join(BASE_DIR, "results.csv"))
    print(f"\n训练结果图已保存: {os.path.join(BASE_DIR, 'results.png')}")
    print(f"逐轮指标表已保存: {os.path.join(BASE_DIR, 'results.csv')}")

    model.eval()
    with torch.no_grad():
        logits = model(X_test.to(device))
        probs = F.softmax(logits, dim=1)   # softmax 输出 10 类概率
        pred = probs.argmax(dim=1).cpu()

    test_acc = (pred == Y_test).float().mean().item()
    print(f"\n测试集准确率: {test_acc:.4f}")

    print("\n前 5 条测试样本的 softmax 输出:")
    for i in range(5):
        p = probs[i].cpu().numpy()
        print(
            f"样本 {i}: 预测={pred[i].item()}  真实={Y_test[i].item()}  "
            f"预测概率={p[pred[i].item()]:.4f}"
        )
        print(f"         全部 10 类概率={np.round(p, 3)}")


if __name__ == "__main__":
    main()
