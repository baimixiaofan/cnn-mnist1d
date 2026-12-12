"""验证两个疑点。

1) "训练准确率不如测试集"：训练时统计的是 Dropout 开启状态下的准确率，
   这里用同一个模型分别以 train 模式（Dropout 开启）和 eval 模式（Dropout 关闭）
   统计训练集准确率，看公平口径下是否恢复正常顺序。

2) 是否"面向测试集训练"：用 seed=123 重新生成 20000 条从未参与任何训练/选参的样本，
   评估在 seed=42 训练集上训练的两个模型（无正则、Dropout=0.5）。
"""

import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

import cnn_mnist1d_l2 as lib          # noqa: E402
import cnn_aggressive_reg as agg      # noqa: E402
from mnist1d.data import get_dataset_args, make_dataset  # noqa: E402

DEVICE = lib.DEVICE


@torch.no_grad()
def accuracy(model, x, y, dropout_on=False):
    """按 512 一批计算准确率；dropout_on=True 时保持 Dropout 开启（训练时口径）。"""
    model.train(dropout_on)
    correct = 0
    for i in range(0, len(x), 512):
        xb = x[i:i + 512].to(DEVICE)
        pred = model(xb).argmax(dim=1).cpu()
        correct += (pred == y[i:i + 512]).sum().item()
    return correct / len(x)


def row_hashes(x_tensor):
    return {row.tobytes() for row in np.ascontiguousarray(x_tensor.numpy().squeeze(1))}


def main():
    print("重新训练两个模型（流程与之前完全相同）...")
    model_reg, hist_reg = agg.train_one(
        0.0, 0.0, lib.X, lib.Y, lib.X_test, lib.Y_test, epochs=100
    )
    model_drop, hist_drop = agg.train_one(
        0.0, 0.5, lib.X, lib.Y, lib.X_test, lib.Y_test, epochs=100
    )

    print("\n========== 疑点 1：训练 vs 测试准确率的统计口径 ==========")
    for name, model in [("无正则", model_reg), ("Dropout=0.5", model_drop)]:
        test_acc = accuracy(model, lib.X_test, lib.Y_test, dropout_on=False)
        train_eval = accuracy(model, lib.X, lib.Y, dropout_on=False)
        train_drop = accuracy(model, lib.X, lib.Y, dropout_on=True)
        print(
            f"{name:12s} | 训练集（eval 模式）{train_eval:.4f} | "
            f"训练集（Dropout 开启）{train_drop:.4f} | 测试集 {test_acc:.4f}"
        )

    print("\n========== 数据重叠检查 ==========")
    train_h = row_hashes(lib.X)
    test_h = row_hashes(lib.X_test)
    print(f"原训练集 {len(train_h)} 条 | 原测试集 {len(test_h)} 条 | "
          f"完全相同样本数: {len(train_h & test_h)}")

    print("\n========== 疑点 2：全新生成的数据集（seed=123） ==========")
    args = get_dataset_args()
    args.seed = 123
    args.num_samples = 20000
    args.train_split = 0.0          # 全部作为"测试"部分返回
    fresh = make_dataset(args)
    X_fresh = torch.tensor(fresh["x_test"], dtype=torch.float32).unsqueeze(1)
    Y_fresh = torch.tensor(fresh["y_test"], dtype=torch.long)
    fresh_h = row_hashes(X_fresh)
    print(f"全新样本 {len(X_fresh)} 条 | 与原训练集完全相同的样本数: {len(train_h & fresh_h)}")

    for name, model in [("无正则", model_reg), ("Dropout=0.5", model_drop)]:
        orig = accuracy(model, lib.X_test, lib.Y_test)
        fresh_acc = accuracy(model, X_fresh, Y_fresh)
        print(f"{name:12s} | 原测试集 {orig:.4f} | 全新测试集 {fresh_acc:.4f}")


if __name__ == "__main__":
    main()
