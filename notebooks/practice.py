# %% [markdown]
"""
# 亲手拆解 MicroVLA 与 JEPA
## 学习目标 · Goal

用同一台电脑完成五件事。每道题先写预测，再按 Shift + Enter 运行。

1. 在双摄画面里找到黑碗，把 80 步分成 5 个动作块。
2. 用真实模型重算一行，观察词序在哪里丢失。
3. 为不完整示范写掩码，让一个最小动作头记住八个样本。
4. 比较时间对比、预测未来和复制当前这三个目标。
5. 从 SO‑101 验证集的预测文件重新算分，检查哪几个种子真的进步了。

[原论文](https://openreview.net/forum?id=hpx4c5nDsy)讲的是 8 查询、静态文本。第一段仿真用[作者后续的 seqGRU](https://huggingface.co/Ngseo/microvla-seqgru-libero)。后面的水果示范使用本项目自行训练的 6 关节策略。两者动作空间不同。这本练习册全程在 CPU 上运行，没有硬件控制代码。
"""
# %% [markdown]
"""
## 环境与输入 · Setup

使用本目录 `.venv/bin/python` 作为内核。默认项目目录或 `notebooks/` 为工作目录。第 1 节用仓库附带的仿真，第 2 节起先[恢复所需资源](../RESOURCES.md)。第 4 节需要 Spatial 示范首个分片，最后两节需要完成水果对比实验。找不到包请按[本机实验室](../docs/04-lab.md)先恢复环境。图像采用本机录像的无损观测数组，和 H.264 视频会有压缩差异。

下面用到三个 Python 约定。`x.shape` 从左到右数轴长，`x[0]` 取第一项，`x[:, 6]` 取每一行的第七个数。索引从 0 开始。
"""
# %%
from pathlib import Path
import json
import sys

ROOT = next(folder for folder in [Path.cwd(), *Path.cwd().parents]
            if (folder / "microvla/model.py").is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import font_manager
from microvla.model import load_policy, static_recipe, TextAdapter
from microvla.data import read_shard, shards, resize, transform
from microvla.train import info_nce, masked_l1
from microvla.sim import command

torch.set_num_threads(4)
torch.manual_seed(42)
np.set_printoptions(precision=5, suppress=True)
fonts = [f.name for f in font_manager.fontManager.ttflist]
font = next((f for f in ["Noto Sans CJK JP", "Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei"]
             if f in fonts), "DejaVu Sans")
plt.rcParams.update({"figure.dpi": 115, "font.family": font, "axes.unicode_minus": False,
                     "axes.spines.right": False, "axes.spines.top": False,
                     "axes.labelcolor": "#1a3834", "axes.titleweight": "bold", "font.size": 10})
green, rust = "#006957", "#b0441a"
def record(path):
    return json.loads((ROOT / path).read_text())

print("Python", sys.version.split()[0], "· torch", torch.__version__, "· 字体", font)
# %% [markdown]
"""
## 分步实验 · Steps
### 1　两幅图，一句话，一段动作

想一想，逐步记录的 80 个状态和模型预测的 5 个动作块应该怎样对齐？先把 `t` 改成 41 或 42，观察最后一维。
"""
# %%
with np.load(ROOT / "examples/pilot/spatial_00_00.npz", allow_pickle=False) as f:
    words = f["text"].item()
    views = f["rgb_at_replans"]
    state = f["states"]
    chunks = f["predictions"]
    sent = f["executed"]

t = 42                 # 可改为 0 到 79
horizon = chunks.shape[1]
block, row = divmod(t, horizon)
switches = np.flatnonzero(np.diff(sent[:, 6])) + 1

print(words)
print("图像、状态、预测、执行", views.shape, state.shape, chunks.shape, sent.shape)
print(f"在 t={t}，使用第 {block+1} 块的第 {row+1} 行，最近输入取自 t={block*horizon}")
print("原始预测", chunks[block, row])
print("实际控制", sent[t], "  夹爪切换", switches)
# %%
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), layout="constrained")
for ax, img, name in zip(axes, views[block], ["外部相机", "腕部相机"]):
    ax.imshow(img)
    ax.set_title(f"{name}  ·  t = {block*horizon}  ·  裁剪前")
    ax.axis("off")
plt.show()
# %% [markdown]
"""
**读图**　固定机位告诉策略抓取目标相对桌面的位置，腕部相机帮助观察末端附近。轨迹 t=42 的最后一维由负转正，只能说明发出了闭合命令。真实接触、夹紧和物体是否掉落要另外测。
"""
# %%
fig, ax = plt.subplots(figsize=(8.3, 3.3), layout="constrained")
time = np.arange(len(sent))
ax.step(time, sent[:, 6], where="post", color=green, linewidth=2.4, label="夹爪指令")
ax.plot(time, sent[:, 2], color=rust, linewidth=1.8, label="Z 方向控制")
for i in range(0, len(sent), horizon):
    ax.axvline(i, linestyle="--", color="#647572", alpha=.65, label="重新看图" if i == 0 else None)
ax.scatter(switches, sent[switches, 6], s=70, color=green, zorder=5)
ax.annotate("发出闭合指令", (42, 1), (26, .57), arrowprops={"arrowstyle":"->"})
ax.set(xlabel="动作序号 t（每步 50 ms）", ylabel="无量纲命令",
       title="黑碗任务 · 策略每 16 步重新看图", ylim=(-1.25, 1.22), xlim=(-1, 80))
ax.set_xticks([0, 16, 32, 42, 48, 64, 80])
ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.29), frameon=False)
plt.show()
# %% [markdown]
"""
### 2　重新跑一次神经网络

模型输出的是每个动作坐标的标准分数。乘训练标准差、加均值得到控制量。`command` 只对应 LIBERO 的 OSC_POSE 规则。这里用视觉、文本、融合和动作头四个函数，把中间形状打印出来。
"""
# %%
model = load_policy("cpu")
a, w = views[block]
batch = np.array([[resize(a, .9, interp="pil"), resize(w, interp="pil")]])
rgb = transform(batch, "cpu")
proprio = torch.from_numpy(state[block*horizon][None])
with torch.inference_mode():
    visual = model.images(rgb[:, 0], rgb[:, 1])
    text = model.embed([words])
    condition = model.features(visual, text, proprio)
    z = model.head(condition, model.recipe)
    u = model.denormalize(z)[0]
    executed = command(u[row].numpy())
print("两路 patch 特征、文字、融合、标准化动作块")
print(*(tuple(x.shape) for x in (visual, text, condition, z)))
print("X 轴", float(z[0, row, 0]), "×", float(model.action_std[0]),
      "+", float(model.action_mean[0]), "=", float(u[row, 0]))
print("重算的控制量", np.array(executed))
print("本块最大偏差", np.abs(u.numpy()-chunks[block]).max())
# %% [markdown]
"""
**为什么看到 3,136？** 这是作者后续结构，16 个查询各 192 维，再加 64 维本体感觉。原文的 8 个查询对应 8 × 192 + 64 = 1,600。同名方法的不同版本也要先验形状。
### 3　两个不同任务，模型能区分吗？

同一批词，互换被搬物体和目的地。检验分词多重集合和向量。接着把第二句话的 `white` 换成 `blue`，观察哪条断言需要更改。
"""
# %%
roles = ["put the black bowl on the white plate", "put the white plate on the black bowl"]
lookup = TextAdapter(use_gru=False)
token_lists = [lookup.tokenizer.encode(s, add_special_tokens=False).ids for s in roles]
same_tokens = sorted(token_lists[0]) == sorted(token_lists[1])
with torch.no_grad():
    mean_text = lookup(roles, static_recipe())
    ordered_text = model.embed(roles)
print("同一组词元", same_tokens)
print("查表均值最大差", (mean_text[0]-mean_text[1]).abs().max().item())
print("双向 GRU 最大差", (ordered_text[0]-ordered_text[1]).abs().max().item())
# %% [markdown]
"""
均值的加法可交换。知道两个向量不同，只能说后面的网络有机会区分指令。还需要在同样的场景里逐一检查各自目标是否实现。[实测对照](../docs/05-results.md)包含 40 条任务。
### 4　示范到末尾了，怎样训练？

从第一条示范的倒数第五帧开始，构造长度 16 的目标。人为把补齐处的预测改成 100，再比较普通均值与正确的掩码均值。
"""
# %%
demo = next(read_shard(shards("spatial")[0]))
start = len(demo.action) - 5
target = torch.zeros(1, 16, 7)
target[0, :5] = torch.from_numpy(demo.action[start:])
valid = torch.arange(16)[None, :] < 5
guess = target.clone()
guess[0, 5:] = 100
print("示范", demo.language)
print("有效行", valid.int().tolist())
print("算上无效行的均值", (guess-target).abs().mean().item())
print("只看有效动作", masked_l1(guess, target, valid).item())
# %% [markdown]
"""
### 5　训练最小动作头

下面为了练习反向传播，只用 8 组本体状态去记各自的第一步控制。训练对象是一个小 MLP。先看能否记住，再看下一组 8 个样本。两组都来自同一条示范，后一组只能说明局部外推的风险，不能衡量跨任务泛化。
"""
# %%
torch.manual_seed(42)
position = torch.from_numpy(demo.state[:16])
x = (position - position[:8].mean(0)) / position[:8].std(0).clamp_min(.001)
y = torch.from_numpy(demo.action[:16])
head = torch.nn.Sequential(torch.nn.Linear(8, 64), torch.nn.ReLU(), torch.nn.Linear(64, 7))
optim = torch.optim.Adam(head.parameters(), lr=.01)
history = []
for step in range(401):
    error = (head(x)-y).abs().mean(1)
    loss = error[:8].mean()
    if step in (0, 100, 400):
        history.append([step, loss.item(), error[8:].mean().item()])
    if step < 400:
        optim.zero_grad()
        loss.backward()
        optim.step()
for i, left, right in history:
    print(f"更新 {i:3} 次    训练 L1 {left:.5f}    后八帧 L1 {right:.5f}")
# %% [markdown]
"""
训练误差从约 0.36 降到约 0.008，后八帧在第 400 步仍约 0.77。后八帧的状态超出了前八帧的取值范围，若某一维训练波动特别小，标准化也可能放大偏移。不要只凭能记住八个样本就推断抓取会成功。

### 6　时间对比与 JEPA 在学什么？

构造 4 对一一对应的单位向量。InfoNCE 希望对角线的相似度比批内其他配对高。故意错位后，答案标签仍然指向对角线。再让所有向量坍缩到同一点，观察没有区别时的损失。
"""
# %%
four = torch.eye(4)
collapsed = torch.ones_like(four)
print("配对正确", info_nce(four, four).item())
print("正例错位", info_nce(four, four.roll(1, 0)).item())
print("全部相同", info_nce(collapsed, collapsed).item(), "  随机猜四选一", np.log(4))
# %% [markdown]
"""
JEPA 类辅助项比较**预测的目标表征**和**目标编码器给出的未来表征**。本练习的目标来自冻结的 Theia，维度为两机位 × 四象限 × 192。预测器是否有用，先和直接复制当前向量比。下面从[公开的 SO‑101 双摄示范](https://huggingface.co/datasets/aaronsu11/so101_fruit)缓存重算 2,383 个有效时间对。单次占用几百 MB 内存，不必加载整个训练集。

`stride=4` 指每隔 4 帧保存视觉特征。要预测 8 帧后的特征，缓存里移 2 格。真实动作条件仍用原始时间线上的前 8 个动作，不能每隔四步再取一个动作。
"""
# %%
from microvla.predictive import Auxiliary, spatial_target, future_indices
from hardware.fruit_data import metadata, STRIDE, TEXT
from hardware.fruit_train import RecordedJointPolicy, arrays

test_rows = [r for r in metadata() if r["val"]]
tokens, q, delta, mask, is_val, label, episode = arrays(test_rows)
pooled = torch.cat([spatial_target(part) for part in tokens.split(32)])
future_id, good = future_indices(torch.arange(len(tokens)), episode, 8 // STRIDE)
indices = torch.where(good)[0]
print("轨迹、锚点、有效时间对", len(test_rows), len(tokens), len(indices))
print("视觉特征", tuple(tokens.shape), "四象限池化后", tuple(pooled.shape))
# %% [markdown]
"""
取训练种子 9，加载带动作条件的残差预测器。策略分支在看不到未来时先产生动作，再把这些动作传给辅助分支。专家动作仅作为离线对照。
"""
# %%
root = ROOT / "runs/fruit_compare/s9/jepa_ac_res"
policy_file = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
predictor_file = torch.load(root / "auxiliary.pt", map_location="cpu", weights_only=True)
arm = RecordedJointPolicy().eval()
arm.load_state_dict(policy_file["state"], strict=True)
arm.action_mean.copy_(torch.tensor(policy_file["mean"]))
arm.action_std.copy_(torch.tensor(policy_file["std"]))
predictor = Auxiliary("jepa_ac_res", action_dim=6, gap=8).eval()
predictor.load_state_dict(predictor_file["aux"], strict=True)
latent = (pooled - predictor_file["mean"]) / predictor_file["std"]
current = latent[indices]
future = latent[future_id[indices]]
def mae(estimate):
    return (estimate-future).abs().mean().item()
print("先算复制基线", mae(current))
# %%
with torch.inference_mode():
    phrases = arm.embed(TEXT)
    condition = torch.cat([arm.condition(tokens[g].float(), phrases[label[g]], q[g])
                           for g in indices.split(32)])
    policy_action = torch.cat([arm.head(h, arm.recipe) for h in condition.split(32)])
    expert_action = arm.normalize(delta[indices])
    forecasts = {"copy": mae(current)}
    for key, action in [("expert", expert_action), ("policy", policy_action)]:
        change = torch.cat([predictor.predict(h, a)
                            for h, a in zip(condition.split(32), action.split(32))])
        forecasts[key] = mae(current + change)
    for key, value in forecasts.items():
        print(f"{key:>7}    未来特征误差 {value:.6f}")
# %% [markdown]
"""
这个种子下，残差预测用专家动作约 0.34818，用策略动作约 0.34977，均比复制当前的 0.35146 略低。五个种子用策略动作的平均误差约 0.35237，已经高于复制基线。只挑第一组就会漏掉反例。

保持同一段录像的未来不变，换掉动作输入，只能测试预测敏感性。若想知道“执行另一条动作后会怎样”，得让环境从同一初态真正执行那条动作。也要避免因为某次离线预测均值更小，就把它写成了机械臂任务成功率。
### 7　哪种训练目标改善了动作？

重新读取每次运行保存的关节偏移预测，遮掉轨迹尾部的无效行。对每个坐标除以训练集动作标准差，再在有效动作上取平均。横轴为 BC 的误差减去比较方法的误差，正值代表改进。每一行都使用相同的五个训练种子。
"""
# %%
seeds = [9, 17, 29, 41, 63]
names = {"bc":"动作监督", "temporal":"时间对比", "jepa":"预测未来", "jepa_ac":"动作条件预测",
         "static":"重建当前", "shuffled":"打乱未来", "jepa_res":"预测变化量", "jepa_ac_res":"动作条件变化量"}
def replay_error(seed, method):
    folder = Path(f"runs/fruit_compare/s{seed}/{method}")
    scale = np.array(record(folder / "summary.json")["delta_std"])
    with np.load(ROOT / folder / "heldout.npz", allow_pickle=False) as data:
        assert data["mask"].sum() == 38160
        assert np.array_equal(data["ids"], episode.numpy())
        error = (np.abs(data["vla"]-data["truth"])/scale).mean(axis=-1)
        return error[data["mask"]].mean()

scores = {m: np.array([replay_error(s, m) for s in seeds]) for m in names}
for m, values in scores.items():
    print(f"{m:<13}    均值 {values.mean():.5f}    五次中改善 {(values < scores['bc']).sum()} 次")
# %%
methods = list(names)[1:]
gains = np.stack([scores["bc"]-scores[m] for m in methods])
fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
ax.axvline(0, color="#52635f", linestyle="--", linewidth=1)
for j, (seed, symbol, color) in enumerate(zip(seeds, ["o","^","s","D","P"],
                                              [green, rust, "#595aaa", "#ad3e7b", "#007aa5"])):
    ax.scatter(gains[:, j], np.arange(len(methods))+(j-2)*.1, label=f"种子 {seed}",
               s=44, marker=symbol, color=color)
ax.set_yticks(range(len(methods)), [names[m] for m in methods])
ax.invert_yaxis()
ax.set_xlabel("动作标准化 L1 改善量（BC 减各方法，右边更好）")
ax.set_title("SO‑101 水果 · 40 条验证轨迹 × 5 个配对种子", loc="left")
ax.grid(axis="x", alpha=.2)
ax.legend(ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.08), fontsize=9)
plt.show()
# %% [markdown]
"""
## 交叉检查 · Checks

看散点是否跨越零线，能从头算出的地方就和已保存的结果对照。若你改过输入，下面的原始实验断言可能不再成立。它们也是辨别改动影响范围的工具。
"""
# %%
assert switches.tolist() == [42]
assert len(sent) == len(state) == 80
np.testing.assert_allclose(executed, sent[t], atol=5e-5)
np.testing.assert_allclose(u.numpy(), chunks[block], atol=5e-5)
assert same_tokens and torch.allclose(mean_text[0], mean_text[1], atol=1e-6)
assert history[-1][1] < history[0][1]
assert len(indices) == 2383 and (episode[indices] == episode[future_id[indices]]).all()
stored = record("runs/analysis/fruit_forecast.json")["models"]["jepa_ac_res"]
for key, value in forecasts.items():
    np.testing.assert_allclose(value, stored["runs"][0][key]["average"], atol=2e-6)
groups = record("runs/analysis/fruit.json")["groups"]
for key, values in scores.items():
    np.testing.assert_allclose(values, groups[key]["vla"]["each"], atol=1e-6)
print("通过。核对了仿真动作、词元、预测对、预测器与全部 40 组动作误差。")
# %% [markdown]
"""
**读数小结**　五种子的 BC 均值约 0.45675，时间对比约 0.44655，动作条件预测约 0.44740。后者在五次中有四次优于 BC，另一次几乎相等。重建当前也改善，不能据此断定改善一定来自学到了未来。完整的分组区间、错配动作和识别限制见[真实示范研究](../docs/11-jepa-results.md)。

## 下一步 · Next Steps

- 把 `t` 换成 0、16、79。预言哪一幅图会变，哪些时刻还会沿用同一幅图。
- 给 `four` 加一点随机噪声，再改变温度。记录错配损失对温度是否更敏感。
- 分别用香蕉、苹果、橙子做验证。查看 [fruit_report.py](../scripts/fruit_report.py) 如何按轨迹而非帧重采样。
- 阅读[闭环比较](../docs/13-frozen.md)。选择你预期最好的方法，在看仿真成绩之前写下理由，检验离线排序能否预测控制表现。
"""
