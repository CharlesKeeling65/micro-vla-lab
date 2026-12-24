# %% [markdown]
"""
# 零显卡入门　从黑碗到 JEPA

**本节收获**　亲手把一句指令和两幅图变成可以核查的数字。第一部分重放真实的仿真记录，第二部分用小数组解释模型，第三部分重算不同研究结论的分母。适合刚学 Python 的读者，约 45 分钟。

不用下载模型和训练集，无需 PyTorch。先读[第一小时](../docs/00-first-hour.md)，打开完整课程目录，在 Jupyter 中从上往下运行。只需 Python 3.10 以上、NumPy、Matplotlib 和自己的笔记本内核。代码只读取仓库附带的仿真记录。初学者可先按 Shift + Enter 跑一遍，再改标着“试一试”的数字。这里不会连接硬件。

**横向读表**　`a[t]` 是第 t 个时刻的一整行，`a[:, 6]` 代表每行第 7 列，`a.shape` 给出各个轴的长度。Python 从 0 开始编号。遇见打印结果，先说出行和列各指什么。
"""
# %%
from pathlib import Path
from collections import Counter, defaultdict
import csv
import numpy as np
import matplotlib.pyplot as plt

root = next(d for d in [Path.cwd(), *Path.cwd().parents] if (d / "notebooks/basics.py").is_file())
folder = root / ("examples" if (root / "examples/pilot/spatial_00_00.npz").is_file() else "runs")
np.set_printoptions(precision=4, suppress=True)
plt.rcParams.update({"figure.dpi": 112, "axes.spines.right": False, "axes.spines.top": False,
                     "font.size": 10, "axes.titleweight": "bold", "axes.labelcolor": "#173e36"})
green, orange, slate = "#01675b", "#b34d20", "#536864"
print("从", folder.name, "读取仿真结果。NumPy", np.__version__)
# %% [markdown]
"""
## 一　还原一次重规划

先猜一猜，动作序列有 80 步，完整输入对数也得是 80 吗？这里用的是[作者后续的 seqGRU](https://huggingface.co/Ngseo/microvla-seqgru-libero)的一次成功回合。每一步记录控制量，每次调用策略才保存双摄输入。`np.load` 打开一个把多项数组放在一起的压缩文件，`allow_pickle=False` 让它只读常规数值和文本。
"""
# %%
with np.load(folder / "pilot/spatial_00_00.npz", allow_pickle=False) as trace:
    print(trace["text"].item())
    images = trace["rgb_at_replans"]
    predictions = trace["predictions"]
    sent = trace["executed"]
    states = trace["states"]
print("两路图像", images.shape, "预测", predictions.shape)
print("执行动作", sent.shape, "机器人状态", states.shape)
assert images.shape[:2] == (5, 2) and predictions.shape == (5, 16, 7)
# %% [markdown]
"""
两路相机各看见 256 × 256 个像素，每个像素记录红绿蓝 3 个数。模型还需要先对图像做裁剪、缩放和标准化。下面显示原始输入。第 0 至 15 步用第 1 块，第 16 至 31 步用第 2 块。`divmod(a, b)` 同时返回整数商和余数。**试一试**　把 t 改成 15、16、41 或 42，找出重新看图与改变夹爪的时刻。
"""
# %%
t = 42
horizon = predictions.shape[1]
assert 0 <= t < len(sent)
block, row = divmod(t, horizon)
print(f"第 {block+1} 块第 {row+1} 行，图像取自 t={block*horizon}。每行间隔 1/20 秒。")
print("动作头给出", predictions[block, row])
print("仿真器收到", sent[t])

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained")
for ax, view, label in zip(axes, images[block], ("Table", "Wrist")):
    ax.imshow(view)
    ax.set_title(f"{label}    /    t = {block*horizon}")
    ax.set_axis_off()
plt.show()
# %% [markdown]
"""
预测的每一行有位置增量、旋转增量和夹爪这三部分。**这里是仿真控制量**，不可原样用在真实舵机上。先把所有值压进 [−1, 1]，再将最后一维按符号二值化。本实验把非负数处理为闭合，负数处理为张开。用 `reshape(-1, 7)` 合并块和块内时间这两个轴。这里五块恰好全部执行完毕，提前结束时要截掉尚未执行的尾部。
"""
# %%
raw = predictions.reshape(-1, 7)[:len(sent)]
reconstructed = np.clip(raw, -1, 1)
reconstructed[:, 6] = np.where(reconstructed[:, 6] >= 0, 1., -1.)
switch = np.flatnonzero(np.diff(reconstructed[:, 6])) + 1
print("夹爪指令切换", switch, "回放最大绝对差", np.abs(reconstructed - sent).max())
np.testing.assert_allclose(reconstructed, sent, atol=1e-6, rtol=0)
assert 42 in switch

fig, ax = plt.subplots(figsize=(8.2, 3.0), layout="constrained")
for start in range(0, len(sent), horizon):
    if (start//horizon) % 2 == 0:
        ax.axvspan(start, start+horizon, color="#e3f1eb", zorder=-2)
ax.plot(raw[:, 6], color=green, label="head output", lw=2)
ax.step(np.arange(len(sent)), sent[:, 6], where="post", color=orange, label="command", ls="--", lw=2)
ax.axvline(t, c=slate, ls=":")
ax.scatter(t, sent[t, 6], s=50, c=orange, zorder=4)
ax.set(xticks=np.arange(0, 81, 8), yticks=[-1, 0, 1], xlim=(0, 80), ylim=(-1.42, 1.43),
       xlabel="Control step   /   20 Hz", ylabel="Gripper")
ax.legend(ncol=2, loc="center right", frameon=False, bbox_to_anchor=(1, .30))
plt.show()
# %% [markdown]
"""
**怎样读图**　底色每 16 步变化一次，绿线是连续预测，橙线是实际控制命令。命令闭合还得检查物体是否随夹爪移动。如果改成每 4 行就重新问模型，那么 80 步需要问 20 次，此时这份记录只保存了 5 次输入。不能把 5 次预测重复 4 遍就当作新的闭环实验。

## 二　手算语言、注意力和三种训练目标

下面使用手写的数字，便于检查每个符号。它们不代表某个权重训练后的真实输出。

### 2.1　为什么文字均值会丢词序

把每个词映射成两个数，取每列均值。若两条命令的词完全一样，只把红色和蓝色交换，会怎样？`axis=0` 是按列合并所有行。
"""
# %%
word = {"move":[0., 0.], "red":[1., 0.], "to":[.5, .5], "blue":[0., 1.]}
def text_mean(sentence):
    return np.mean([word[token] for token in sentence.split()], axis=0)
a = text_mean("move red to blue")
b = text_mean("move blue to red")
print("搬红块", a, "搬蓝块", b)
np.testing.assert_allclose(a, b)
# %% [markdown]
"""
在相同观测和相同状态下，如果整个语言输入只剩这两个数，确定性函数无法给出两条不同的动作。增加词表维度也保留了均值的交换性。到[第 17 章](../docs/17-roles.md)看看在有顺序的编码器上是否真的学到了两个角色。

### 2.2　一条查询怎样读图

两块图像区域各提供一个检索向量 K 和一个内容向量 V。查询向量 Q 与各个 K 点积，除以维度平方根，再做 softmax 得到相对权重。`@` 是矩阵乘法，`.T` 是行列互换。下例的两个点积是 2 和 0。**试一试**　把 Q 改成 `[[0., 2.]]` 然后重跑，注意权重之和与读出的两个数。
"""
# %%
def softmax(x):
    shifted = x - x.max(axis=-1, keepdims=True)  # 同一行先减最大值，防止指数过大
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)

Q = np.array([[2., 0.]])
K = np.array([[1., 0.], [0., 1.]])
V = np.array([[3., 1.], [1., 5.]])
scores = Q @ K.T / np.sqrt(K.shape[1])
weights = softmax(scores)
print("匹配分数", scores, "读取比例", weights, "加权读出", weights @ V)
np.testing.assert_allclose(weights.sum(axis=1), 1)
print("论文里 8 个 192 维查询加 64 维状态，共", 8*192 + 64, "维")
# %% [markdown]
"""
### 2.3　行为克隆损失

在轨迹末尾只剩两步时，训练数组可能还有第三行补零。请算一次绝对误差。行 1 两个坐标都正确，行 2 只有一个坐标错了 1，合计 4 个有效坐标，所以答案是 0.25。这里用 2 维小数组，换成 7 维算法相同。
"""
# %%
target = np.array([[0., 1.], [2., 1.], [0., 0.]])
estimate = np.array([[0., 1.], [3., 1.], [9., 9.]])
valid = np.array([True, True, False])
error = np.abs(estimate-target)
print("全部平均", error.mean(), "仅有效坐标", error[valid].mean())
assert error[valid].mean() == .25
# %% [markdown]
"""
有时位移单位小而角度单位大。为防止某个量纲主导误差，先用**训练集**估计每列均值 μ 和标准差 σ，以 `z=(x−μ)/σ` 训练。预测后用 `x=z×σ+μ` 还原。验证数据也要用训练集的 μ 和 σ。此处给常数列一个保护值，避免除零。课程的 8 查询主训练在这个标准化空间计算掩码 L1，执行前用各维尺度还原。这里的均值和标准差是教学样例，可对照[训练代码](../microvla/train.py)中的 `m.normalize` 和[推理代码](../microvla/model.py)中的 `denormalize`。
"""
# %%
train = np.array([[1., 2.], [2., 10.], [3., 18.]])
mu = train.mean(axis=0)
sigma = np.maximum(train.std(axis=0), 1e-6)
z = (train-mu)/sigma
print("每列均值", mu, "标准差", sigma, "标准化首行", z[0])
np.testing.assert_allclose(z*sigma+mu, train)
# %% [markdown]
"""
### 2.4　对比学习和预测特征怎样区分

时间对比从这一批候选中找配对。第一段有两对，正确配对在相似度矩阵对角线上。先把每个向量除以自己的长度，再算点积。单向损失取每行正确列的负对数概率并求平均，双向版本把行列对调再算一次，最后平均。**试一试**　把温度从 0.5 改为 0.1，看概率与损失。若所有样本的特征完全相同，两列各占一半。
"""
# %%
def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
def match_loss(x, y, tau=.5):
    assert tau > 0 and x.shape == y.shape and len(x) > 1
    sim = (normalize(x) @ normalize(y).T) / tau
    both = [np.logaddexp.reduce(mat, axis=1) - np.diag(mat) for mat in (sim, sim.T)]
    return softmax(sim), np.mean(both)

now = np.eye(2)
later = np.array([[.9, .1], [.2, .8]])
probability, good = match_loss(now, later)
_, mixed = match_loss(now, later[::-1])
_, flat = match_loss(np.ones_like(now), np.ones_like(later))
print("行概率", probability, "正确配对", good, "打乱配对", mixed, "全部相同", flat)
assert good < flat < mixed and np.isclose(flat, np.log(2))
# %% [markdown]
"""
JEPA 式训练的一个简化形式是预测另一个时间点的特征。这里用冻结特征和平方误差演示，不涉及预训练、目标网络更新或图像重建。假设特征的第一个数是位置，第二个数是不会动的背景。已知朝哪边走一步，能不能胜过直接复制当前位置？再把两条动作互换。
"""
# %%
z0 = np.array([[0., 5.], [2., 5.]])
action = np.array([[1.], [-1.]])
z1 = np.array([[1., 5.], [1., 5.]])
def predict(z, u):
    return z + u * np.array([.9, 0.])
def mse(y):
    return float(np.mean((y-z1)**2))
copy = mse(z0)
right = mse(predict(z0, action))
swapped = mse(predict(z0, action[::-1]))
print("复制当前", copy, "正确动作", right, "互换动作", swapped)
assert right < copy < swapped
# %% [markdown]
"""
**把三个问题分开**　行为克隆问“我该怎么动”。时间对比问“同一条示范附近的另一帧是哪一个”。动作条件预测问“给定这些动作，稍后可观察到什么”。最后一题还没有告诉我们哪个未来值得去，也没有证明机器人能到达它。

## 三　自己核算论文式实验

### 3.1　三种子，40 个任务，50 个起点

打开课程里冻结视觉的 18,000 行记录。每个训练目标都有 3 次训练，每个种子各 2,000 回合，任务和起点重复使用。按 `(种子, 套件, 任务, 起点)` 匹配。`True` 对应 1，`False` 对应 0。不要用 `bool("False")`，非空字符串会被判为真。
"""
# %%
def load_csv(name):
    with (folder / "analysis" / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))

rows = load_csv("extended.csv")
paired = defaultdict(dict)
counts = Counter()
for r in rows:
    key = (r["seed"], r["suite"], r["task"], r["episode"])
    mode = r["mode"]
    assert mode not in paired[key] and r["success"] in {"True", "False"}
    result = int(r["success"] == "True")
    paired[key][mode] = result
    counts[mode] += result
assert len(rows) == 18000 and len(paired) == 6000
assert all(set(p) == {"bc", "temporal", "jepa"} for p in paired.values())
for key, total in counts.items():
    print(f"{key:10s} {total} / {len(paired)} = {total/len(paired):.2%}")
# %% [markdown]
"""
只看成功率会隐藏“各自擅长的题不同”。请找出只有预测组成功、只有 BC 成功的回合各有多少。两个计数相减，除以 6,000，再乘 100 得到百分点。编号一样仍可能有仿真初始状态的偏差，[第 13 章](../docs/13-frozen.md)进一步核查了指纹与区间。
"""
# %%
change = Counter(p["jepa"]-p["bc"] for p in paired.values())
net = change[1]-change[-1]
print("只预测组成功", change[1], "只 BC 成功", change[-1], "同成败", change[0])
print(f"净增加 {net}，差值 {100*net/len(paired):+.2f} 个百分点")
assert net == counts["jepa"] - counts["bc"] == 61
# %% [markdown]
"""
### 3.2　什么时候离线误差会骗人

同样是三次训练，下一份记录只跑每条任务最前面 5 个起点。每个模型的留出误差在 200 个仿真回合里重复记录，因此先按训练种子去重再平均。两个有图策略都能看当前位置，`theia_q` 额外看到最近的关节变化。两个指标的好方向相反。
"""
# %%
results = load_csv("history.csv")
by_seed = defaultdict(dict)
wins = Counter()
sizes = Counter()
for item in results:
    tag, seed = item["mode"], item["training_seed"]
    value = float(item["z_mae"])
    assert by_seed[tag].setdefault(seed, value) == value
    wins[tag] += int(item["success"] == "True")
    sizes[tag] += 1
assert len(results) == 2400 and all(n == 600 for n in sizes.values())
names = ["theia", "theia_q"]
mae = [np.mean(list(by_seed[n].values())) for n in names]
success = [100*wins[n]/sizes[n] for n in names]
for name, err, rate in zip(names, mae, success):
    print(f"{name:10s}  z-MAE {err:.5f}   成功 {wins[name]}/{sizes[name]}  {rate:.2f}%")
assert mae[1] < mae[0] and success[1] < success[0]
# %%
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), layout="constrained")
for ax, values, title, limit, fmt in zip(
        axes, (mae, success), ("z-MAE  /  lower is better", "Success (%)  /  higher is better"),
        (.45, 100), ("%.5f", "%.2f")):
    bars = ax.bar(["Current", "+ history"], values, width=.59, color=[green, orange])
    ax.set(ylim=(0, limit), title=title)
    ax.bar_label(bars, fmt=fmt, padding=5)
plt.show()
print("已重建动作块、核算三种训练目标，并识别出离线误差和闭环的分歧。")
# %% [markdown]
"""
## 自查与下一步

1. 左图下降、右图也下降，哪一张代表改善？只是左图。右图少成功 14 次，但待核对起点和配对区间。不能据此断言关节历史必然有害。
2. 为什么第一段视频只能用于检验保存的动作？记录的是某个策略到达的状态。若把它换成另一个策略，未来看到的图也会变，必须重新运行环境。
3. 试着把 `p["jepa"]` 替换成 `p["temporal"]` 并相应修改断言。时间对比与 BC 净差应为 30 次，即 0.50 个百分点。
4. 完成[第 0 章练习](../index.html#quiz-00)后，再用[模型实操](practice.ipynb)接触真实的 PyTorch 前向计算和示范。还有疑问时回到[基础概念与数学](../docs/01-foundations.md)，或打开[离线结果与闭环](../docs/20-history.md)。
"""
