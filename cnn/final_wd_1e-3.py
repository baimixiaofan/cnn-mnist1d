"""补充实验：按验证集损失挑出的 λ=1e-3，在全量训练集上重训并报告测试结果。"""

import os

import cnn_mnist1d_l2 as lib

WD = 1e-3

model, hist = lib.train_one(WD, lib.X, lib.Y, lib.X_test, lib.Y_test, epochs=100)

lib.plot_results(
    hist,
    os.path.join(lib.BASE_DIR, "results_l2_wd1e-3.png"),
    title=f"MNIST-1D CNN + L2 (weight_decay={WD:g})",
)
lib.save_history_csv(hist, os.path.join(lib.BASE_DIR, "results_l2_wd1e-3.csv"))

for i in (40, 50, 57, 60, 70, 80, 90, 100):
    print(
        f"epoch {i:3d} | test loss {hist['eval_loss'][i - 1]:.4f} "
        f"| test acc {hist['eval_acc'][i - 1]:.4f}"
    )

best_epoch = int(max(range(len(hist["eval_acc"])), key=lambda i: hist["eval_acc"][i])) + 1
print(
    f"\nλ={WD:g} 全量训练 100 轮 | 测试准确率 {hist['eval_acc'][-1]:.4f} "
    f"| 最佳 {max(hist['eval_acc']):.4f}（第 {best_epoch} 轮）| 末轮测试损失 {hist['eval_loss'][-1]:.4f}"
)
