"""对照实验：用完全相同的训练流程（train_one）再跑一次 λ=0，确保公平比较。"""

import cnn_mnist1d_l2 as lib

model, hist = lib.train_one(0.0, lib.X, lib.Y, lib.X_test, lib.Y_test, epochs=100)

print(
    f"λ=0（全量）| 测试准确率 {hist['eval_acc'][-1]:.4f} "
    f"| 最佳 {max(hist['eval_acc']):.4f} | 末轮测试损失 {hist['eval_loss'][-1]:.4f}"
)
