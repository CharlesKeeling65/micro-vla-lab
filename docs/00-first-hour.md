# 第一小时 · 机器人把哪个碗放到哪里？

> **公开课**　[资源与复现说明](../RESOURCES.md) · [在线实验台](../index.html)。文中的“本机”指实验环境。运行 `runs/` 下的示例需按步骤另行生成，网页内的仿真快照与汇总可直接查看。

把这门课想成一次排查。你给机械臂一句英文，它要在有几个相似黑碗的桌上选一个，放到盘子上。我们从它做成这件事的一次真实仿真记录开始，最后再看网络。零基础只需要会在终端复制命令。

**你今天的验收标准**是能暂停视频，指着某一帧说清楚模型看到了什么、下一次何时能纠正错误、怎样知道任务完成。

想边学边算，可以先做[零显卡练习](../notebooks/basics.ipynb)，只需 NumPy 和 Matplotlib。想看真实权重的前向计算，再打开[模型实操](../notebooks/practice.ipynb)，在编辑器中选本项目 `.venv/bin/python`。零显卡练习可以全部执行。模型实操按小节标明依赖，若无权重先读第一节。也可先打开[离线双摄回放](../index.html#replay)，直接点“跳到 t = 42”。

## 0–5 分钟 · 先看，别急着安装

打开 [本机试跑视频](../examples/pilot/spatial_00_00.mp4)。左半幅是固定相机，右半幅是手腕相机。这里用的是作者后来发布的 [seqGRU 权重](https://huggingface.co/Ngseo/microvla-seqgru-libero)，在本机的 LIBERO / MuJoCo 仿真中执行。下文的数字全来自[这次记录](../examples/pilot/spatial_00_00.json)，仅代表这一回合。它和原论文的结构区别见 [论文精读](03-paper.md)。

> pick up the black bowl between the plate and the ramekin and place it on the plate

先找出小烤碗（ramekin）、盘子和黑碗。指令包含两层关系。“between the plate and the ramekin”用于挑选目标，“on the plate”规定结束位置。让模型输出“桌上有碗”对控制没用，它必须在每个时间步给出能改变世界的动作。

| 缩写 | 你看到的具体东西 | 在程序里去哪里找 |
|---|---|---|
| V · Vision | 桌面全局位置和近距离夹爪画面 | [sim.py](../microvla/sim.py) 的 `cameras` |
| L · Language | 选哪个物体，做什么，放哪里 | [model.py](../microvla/model.py) 的 `TextAdapter` |
| A · Action | 往哪里移动、如何旋转、夹爪开合 | 同文件的 `MLPHead` 和 [sim.py](../microvla/sim.py) 的 `command` |
| s · 本体感觉 | 机械臂知道自己的末端位置、姿态和夹爪位置 | `state_vector`，共 8 个数 |

视频的机器人动作由模型预测。环境内部有物体真值来判定输赢，这些物体真值不送给策略。看懂这条分界，就知道为什么这比读取物体坐标再写一段脚本更难。

## 5–15 分钟 · 从动作日志认一个数字

打开 Bash，每开一个新终端执行前两行。先按[复现说明](../RESOURCES.md)建立 uv 环境。只看前 15 分钟时，有 NumPy 就够了。

```bash
# 在解压或克隆后的项目根目录运行
source env.sh
python - <<'PY'
import numpy as np
a = np.load('examples/pilot/spatial_00_00.npz')
print(a['text'].item())
print('每次看图后生成的动作块', a['predictions'].shape)
print('实际发给仿真的动作', a['executed'].shape)
print('第一条指令', a['executed'][0].round(4))
print('夹爪切换的动作序号（从 0 起）', 1+np.flatnonzero(np.diff(a['executed'][:,6])))
PY
```

你会看到 `(5,16,7)`、`(80,7)` 和切换位置 `[42]`。最外层的 5 是这次回合的重规划次数。每次吐出 16 行，每行 7 个数。控制循环取出第一行交给底层执行器，过 50 毫秒取下一行。序号 42 属于第 3 块的第 11 个动作。按 20 Hz 仿真时间计约在 2.1 秒处发出夹紧指令，物理接触可以稍后发生。

第一条控制输入约为 `[0.3093, 0.0486, 0.2756, −0.0102, 0.0732, 0.0067, −1]`。前三项控制末端平移，接着三项控制旋转，最后一项在这里 −1 打开、+1 闭合。**0.3093 不能读作 30.93 厘米**。这是送入仿真 OSC_POSE 控制器的无量纲命令，还要经过控制器缩放、动力学和接触。也不能把 7 个数串口发给 6 个舵机。

若想追到视觉和语言怎样参与，打开[算一次前向](../index.html#forward)。这里专门换到本机训练的 8 查询模型。同一任务首次夹爪切换可能在 t=37，先别把前面后续 seqGRU 的 t=42 套过去。

想再看一个更难的例子，打开[长程视频](../examples/pilot/ten_00_00.mp4)。一局 259 个动作，模型调用 17 次。最后一块只执行 3 个动作就达到了目标，剩下的 13 个作废。

## 15–25 分钟 · 认识训练数据

从这里起按[资源说明](../RESOURCES.md)准备示范和模型。在环境中运行 `python scripts/fetch_data.py --shards 1` 可先取每套件的首个分片。

机器人一段从初始状态到结束的完整记录叫一条轨迹或一个 episode。示范里每个时刻有图像、语言、机器人状态和专家给出的动作。监督学习用前几项猜最后一项。

```bash
python - <<'PY'
from microvla.data import read_shard, shards
e = next(read_shard(shards('spatial')[0]))
print(e.language, len(e.action))
print(e.frames(0)[0].shape, e.frames(0)[1].shape)
print('第一帧状态', e.state[0])
print('从第 5 帧开始的目标块', e.chunk(5).shape)
PY
```

第一条示范要求选择饼干盒旁边的黑碗，共 110 帧。它和刚才的视频是两个不同情景。对照 [示范的桌面图](https://huggingface.co/datasets/openvla/modified_libero_rlds/tree/6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551) 和 [腕部图](https://huggingface.co/datasets/openvla/modified_libero_rlds/tree/6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551)。如果你想训练从第 105 帧开始的动作块，真实动作只剩 5 行。教学脚本在尾部补零，并用布尔掩码从损失里排除补出来的 11 行。直接拼上下一个 episode 会让模型学到瞬移。

## 25–40 分钟 · 亲自执行一次前向

下面的例子只读本地文件，使用 CPU 就可验证输入输出。想使用显卡，把 `dev='cpu'` 改成 `dev='cuda'`。

```bash
python - <<'PY'
import numpy as np
import torch
from microvla.model import load_policy
from microvla.data import transform, resize
dev='cpu'
demo=np.load('examples/pilot/spatial_00_00.npz')
a,w=demo['rgb_at_replans'][0]
rgb=np.array([[resize(a,.9,interp='pil'), resize(w,interp='pil')]])
x=transform(rgb,dev)
s=torch.tensor(demo['states'][:1],device=dev)
model=load_policy(dev)
with torch.inference_mode():
    z=model(x[:,0], [demo['text'].item()], x[:,1], s)
    u=model.denormalize(z)
print('标准化输出', z.shape, z[0,0])
print('反标准化后', u[0,0])
print('与已记录动作块的最大偏差', abs(u.cpu().numpy()[0]-demo['predictions'][0]).max())
PY
```

拿 x 方向手算一遍。网络给出约 0.73473，动作标准差是 0.33552，均值是 0.06278。所以 0.73473 × 0.33552 + 0.06278 ≈ 0.30930。最后一维在反标准化后约 −1.00029，仿真接口再限幅并取符号。CPU 和 GPU 有小浮点差异，若差到 0.1 的量级，优先检查颜色通道、旋转、裁切和文本特殊标记。

## 40–55 分钟 · 实际闭环

```bash
python scripts/evaluate.py --suites spatial --tasks 0 --episodes 1 --video 1 --out runs/my_first
python scripts/summarize.py runs/my_first
```

输入同一条语言，读取当前图像和状态，预测，执行，重新看图。环境判断任务达标或走满上限时退出。打开 `runs/my_first/spatial_00_00.mp4`。相同输出目录会跳过已记录回合，要重跑请指定新目录。首次加载环境会编译部分数值运算，等待比后续长。桌面无窗口属于预期行为。遇到环境问题看 [复现实验室](04-lab.md)。

**对照练习**。将输出目录换成 `runs/my_first_k4`，再加 `--execute 4`。模型依旧预测 16 个动作，只执行前 4 个就看新图。假设两次都恰好走 80 步，前者需要 5 次推理，后者需要 20 次。实际步数、成功与否都可能变化。

## 55–60 分钟 · 不看答案试一次

1. 图像改变但指令不变，策略输入变了吗？如果没重新推理呢？
2. 机器人刚夹偏了，接下来 15 个命令为什么可能让偏差更大？
3. 如何证明策略没有忽略“饼干盒旁边”？

<details><summary>展开参考答案</summary>

1. 新观测变了。若还在执行旧动作块，策略暂时利用不到它。底层关节控制仍可持续反馈。
2. 数据里后续动作来自专家已经夹稳的状态。偏离后机器人遇到了训练中较少出现的状态，固定执行剩余命令又延迟了纠偏。
3. 保持初始位置和图像相同，只换目标描述，同时准备不同目标对应的成功判据。对照动作、接近哪个物体和两种指令各自的成功率。只看向量变了不能证明听懂。

</details>

下一课读 [基础词典与公式](01-foundations.md)。如果时间紧，直接跟 [学习路线](02-roadmap.md) 的第一周走。

