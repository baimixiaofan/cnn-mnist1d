"""诊断：为什么 L2 压住了测试损失，却没有提升测试准确率。

对 λ=0 和 λ=1e-3 两个模型，比较:
  - 训练/测试准确率与损失
  - 正确/错误样本上的平均预测置信度
  - 两个模型预测不一致的样本数与净收益
"""

import torch
import torch.nn.functional as F

import cnn_mnist1d_l2 as lib

y = lib.Y_test


def train_and_probs(wd):
    model, hist = lib.train_one(wd, lib.X, lib.Y, lib.X_test, lib.Y_test, epochs=100)
    with torch.no_grad():
        logits = model(lib.X_test.to(lib.DEVICE))
        probs = F.softmax(logits, dim=1).cpu()
    return hist, probs


probs_by_wd = {}
for wd in (0.0, 1e-3):
    hist, probs = train_and_probs(wd)
    probs_by_wd[wd] = probs

    pred = probs.argmax(dim=1)
    correct = pred == y
    conf = probs.max(dim=1).values
    p_true = probs.gather(1, y.view(-1, 1)).squeeze(1)

    print(
        f"λ={wd:g} | train acc {hist['train_acc'][-1]:.4f} | test acc {correct.float().mean():.4f} "
        f"| test loss {hist['eval_loss'][-1]:.4f}"
    )
    print(
        f"       正确样本平均置信度 {conf[correct].mean():.3f} | "
        f"错误样本平均置信度 {conf[~correct].mean():.3f} | "
        f"真实类平均概率 {p_true.mean():.3f}"
    )
    print(
        f"       错误样本数 {int((~correct).sum())} | 其中置信度>0.9 的占 "
        f"{(conf[~correct] > 0.9).float().mean():.3f}"
    )

p0, p1 = probs_by_wd[0.0], probs_by_wd[1e-3]
pred0, pred1 = p0.argmax(dim=1), p1.argmax(dim=1)

fixed = int(((pred0 != y) & (pred1 == y)).sum())
broken = int(((pred0 == y) & (pred1 != y)).sum())
flip = int((pred0 != pred1).sum())
print(
    f"\n两模型预测不一致: {flip}/1000 条 | "
    f"λ=1e-3 修对 {fixed} 条、弄错 {broken} 条（净 {fixed - broken:+d} 条）"
)

wrong0 = pred0 != y
conf_flip_wrong = p1.max(dim=1).values[wrong0 & (pred1 != y)]
conf_wrong0 = p0.max(dim=1).values[wrong0]
print(
    f"λ=0 做错的 {int(wrong0.sum())} 条样本上: "
    f"平均置信度 {conf_wrong0.mean():.3f} → {conf_flip_wrong.mean():.3f}"
)
