# 端侧实验室 · 能装下，能跑动，能纠偏

> **公开课**　[资源与复现说明](../RESOURCES.md) · [在线实验台](../index.html)。文中的“本机”指实验环境。运行 `runs/` 下的示例需按步骤另行生成，网页内的仿真快照与汇总可直接查看。

[课程入口](../README.md) · [原文成本表](https://openreview.net/forum?id=hpx4c5nDsy) · [改控制周期](../index.html#train) · [实物方案](08-hardware.md) · [工位验收](12-industry.md)

**给第一套系统的建议**　先在已有机器用 FP32 做参照，确定相机时钟、动作范围、输出方向和延迟。准备换到普通小主机时，优先带走[经独立环境检验的 CPU 包（需本地生成）](../RESOURCES.md)。如果存储有限，考虑 W8，但要再测目标芯片的内存与反馈。这里没有在 ESP32 或工厂产线上执行过策略。

## 1　自己跑一个动作块

本项目可以直接执行，不用装新包，不用 GPU 或仿真器。输出是本机双摄录像在第一帧对应的下一块 16×7 控制量，尚未裁切和取夹爪符号。输入相机的旋转已经在录制时完成，不要再次旋转。

```bash
source env.sh
python microvla/edge.py runs/edge/compare/fp32.onnx runs/pilot/spatial_00_00.npz
python microvla/edge.py runs/edge/compare/w8.onnx   runs/pilot/spatial_00_00.npz
python scripts/edge_bundle.py --check
```

在本机另外建了 `.local/edge-venv`，只装了 [8 项含间接依赖的锁定清单](../hardware/portable/requirements.txt)，使用 Python 3.11.11。临时解压后用隔离模式运行，确认环境无 PyTorch、运行未导入 MuJoCo。在黑碗录像的 5 个双摄时刻上，FP32 与 GPU 保存的 560 个数最大相差约 0.0000018，W8 最大相差约 0.02247，两者 80 个夹爪符号均相同。[独立验证日志（需本地生成）](../RESOURCES.md)与[搬到另一台电脑的步骤](../hardware/portable/README.md)。

### 图里和图外各有什么

- 原模型来自[作者后续 seqGRU](https://huggingface.co/Ngseo/microvla-seqgru-libero/tree/82c7512f17e6f25d7f23832c10d9251890f02d15)。在导出时把四套件 40 条英文指令各算一次，保存成一个 [45,314 字节的特征表（需本地生成）](../RESOURCES.md)。这种方法省掉运行时的分词和 GRU，但损失自由文本输入。未知指令会拒绝，不能把中文翻译直接填进去试。
- [输入程序](../microvla/edge.py)接收两幅已正向、uint8、RGB 图。左机位中心保留 90% 边长，腕部全幅，PIL 双线性改到 224×224，进行 ImageNet 标准化，转成每路 `[1,3,224,224]`。本体状态为末端位置 3、轴角 3、夹指 2。图内使用浮点视觉与文字条件预测标准化的 16×7 数组。
- 查[模型卡](../examples/edge/compare/card.json)取均值和标准差做反变换。若送到 LIBERO，还需裁到 [−1,1]，夹爪非负变 +1、负变 −1。实际机器得重新定义状态、动作与保护逻辑。检查每次是否有 NaN、数据过期、相机掉线、时间顺序颠倒或单位不一致。

## 2　测时延先画清边界

每个测试单独启动进程，batch 1，线程数 8，每种输入预热 20 次再逐次测 150 次。CUDA 每次读数前等队列完成。表中 p50 是典型耗时，p95 表示样本里约 95% 调用没有超过该时间，p99 和最大值见原始记录。150 次不足以保证极少发生的尾延迟。测速脚本为 [benchmark.py](../scripts/benchmark.py)。

1. **合成 + 已缓存文字**。张量和文字向量已经在设备上，只计算模型。与很多论文的前向指标最接近。
2. **合成 + 原始文字**。图像与状态仍然在设备上，每次把原始英文重新编码。可用来判断是否值得按指令缓存。
3. **已解码像素到动作块**。重复使用黑碗录像中的 5 个不同双摄观测，输入从 CPU 内存取，包含裁剪、缩放、标准化、必要的数据传输、前向、反标准化、返回、限幅和夹爪取符号。PyTorch 使用已缓存的语言向量，ONNX 从表中取向量。这部分排除了磁盘、取景曝光、视频解码、渲染、总线和舵机响应。

### 这张 Quadro P5000 的读数

表中三项时延都给出 p50 / p95，单位 ms。GPU 测量时其余显卡训练与仿真已停止，CPU 仍在进行冻结实验。独立实现采用固定的第 1,500 步权重制造相同结构的计算负载，时延和此时的动作质量分开评价。两套公开模型均通过本项目重建前向。

| FP32 模型 | 缓存文字 | 原始文字 | 像素到动作 | PyTorch 峰值 MiB |
|---|---:|---:|---:|---:|
| [独立 8 查询](../examples/latency/paper_cuda.json) | 8.93 / 9.78 | 9.57 / 10.59 | 17.05 / 18.64 | 63.83 |
| [公开 seqGRU](../examples/latency/seqgru_cuda.json) | 8.90 / 9.86 | 10.06 / 11.11 | 17.16 / 18.94 | 80.56 |
| [公开 Big BC](../examples/latency/big_cuda.json) | 26.99 / 27.28 | 29.20 / 29.94 | 33.68 / 34.66 | 568.92 |

显存是 PyTorch 本进程统计到的已分配张量峰值。模型文件大小、运行中张量、显存池预留、CUDA 上下文和操作系统报告值含义不同。即使在这次试验中，独立 8 查询的分配峰值为约 64 MiB，预留峰值为 84 MiB。不能把它和作者 3090 的 51 MB 直接解释成架构优劣。

### 换成本机 Xeon，8 线程够不够

CPU 各组分开计时，GPU 的长训练及其取样进程仍在工作，已停掉其余仿真、特征提取和训练。没有设置 CPU 独占或核心绑定。下表均为同样 150 次，单位 ms。最后一列是进程完成这组调用时的常驻内存快照，包含运行库，未测整机峰值。ONNX 版只支持从预存任务表取语言，故没有原始文本测试。运行 [latency_report.py](../scripts/latency_report.py) 可逐次重算[全部 26 组分位数](../examples/analysis/latency.csv)。

| CPU 版本 | 缓存文字 p50 / p95 | 像素到动作 p50 / p95 | 像素到动作 p99 | RSS MiB |
|---|---:|---:|---:|---:|
| [PyTorch 独立 8 查询](../examples/latency/paper_cpu.json) | 20.89 / 21.75 | **25.41 / 26.03** | 26.51 | 496.92 |
| [PyTorch seqGRU](../examples/latency/seqgru_cpu.json) | 21.09 / 22.78 | 25.66 / 26.49 | 27.28 | 490.73 |
| [PyTorch Big BC](../examples/latency/big_cpu.json) | 124.12 / 129.50 | 120.36 / 125.90 | 131.51 | 996.30 |
| [ORT seqGRU FP32](../examples/latency/fp32_ort.json) | 37.92 / 46.91 | 42.22 / 43.64 | 44.39 | 145.27 |
| [ORT 只量化动作头](../examples/latency/head_ort.json) | 36.57 / 39.30 | 41.33 / 42.17 | 44.94 | 140.67 |
| [ORT W8 存储](../examples/latency/w8_ort.json) | 77.83 / 79.54 | 82.25 / 83.38 | 89.30 | 120.55 |
| [ORT 动态量化](../examples/latency/dynamic_ort.json) | 31.41 / 36.14 | 37.22 / 38.48 | 42.58 | 114.47 |

**选型示例**。若假设每次推理都要求 50 ms 内返回，独立实现的 CPU p95 距此还有约 24 ms，用来容纳未测的曝光、排队与控制开销。W8 存储版即使没有相机也超过 50 ms，运行中需要解量化。若按本课 K=16 执行，重规划间隔可更长，还要考虑首次响应、同步停顿与外部扰动。这个 Xeon 的测量不能直接带入 ARM 小主机。

Big BC 的合成前向中位数大于另一段像素到动作计时，缓存文字组的少数尾部值也比另一段更大。各段并非同一次调用分阶段测量，负载、输入、CPU 频率和缓存状态都可能不同。不要把两列直接相减当作预处理时延。对比图体积、速度和成功率时，下面的闭环结果尤其重要。

## 3　文件压缩和闭环验证

**先看坏掉的地方。** 在这台 Xeon 上，把所有支持的常量矩阵乘都做动态量化，图从 49.28 MB 缩到 13.56 MB，但长程任务从 45/50 降到 22/50。只对动作头做动态量化以及仅量化存储的版本保留了更高的闭环成绩。

| 图文件 | 存储策略 | 大小 MB | 标准化 L1 偏差 | 夹爪符号翻转 / 6,784 | 其中基准绝对值 >0.25 |
|---|---|---:|---:|---:|---:|
| [FP32（需本地生成）](../RESOURCES.md) | 原始浮点 | 49.28 | 0.00000110 | 0 | 0 |
| [Head（需本地生成）](../RESOURCES.md) | 12 个动作头矩阵动态量化 | 36.54 | 0.01218 | 4 | 0 |
| [W8（需本地生成）](../RESOURCES.md) | 按通道有符号字节存矩阵，反量化后 FP32 计算 | 13.41 | 0.01375 | 7 | 3 |
| [Dynamic（需本地生成）](../RESOURCES.md) | 适用的常量 MatMul/Gemm 动态量化 | 13.56 | 0.21706 | 384 | 357 |

这里 MB 按 10⁶ 字节算，未计词表和运行时。两种动态量化都用了按通道 QInt8、`reduce_range=True`，激活范围运行时决定。W8 保存每输出通道尺度，权重限制在 [−127,127]。压缩文件大小不等同于峰值工作内存节省。可检查[图转换代码](../scripts/export_edge.py)，按算子名查看哪些节点真的变为整数乘。

**如何得到 6,784**　从 Big BC 在每个任务首个起点的录像取所有重规划图像，共 424 个时刻。每个时刻预测 16 个夹爪值。各图使用同一份输入，与重建的 seqGRU 在 PyTorch CPU FP32 下比较。逐值偏差记录在[审计文件](../examples/edge/compare/audit.json)与[原始张量（需本地生成）](../RESOURCES.md)。这里只检查图转换，不以 Big BC 的动作为真值。连续误差小也可能让接近零的夹爪输出翻号。Dynamic 有 357 个翻转发生在参考值离零超过 0.25 时，说明问题不能只靠调整零点阈值解释。

### 独立开 200 局再看

每行都是模型自身控制机器人。四套件各取前五个初始编号，每套件分母 50。推理用 CPU ONNX Runtime，环境图像由 EGL 生成，跳过非决策帧的中间渲染。

| 模型 | Spatial | Object | Goal | 10 | 汇总 | 对 FP32 的净变化与任务重采样区间，百分点 |
|---|---:|---:|---:|---:|---:|---|
| [FP32](../examples/edge_eval/fp32/summary.json) | 49 | 49 | 44 | 45 | **187/200** | 基准 |
| [Head](../examples/edge_eval/changes/head.json) | 47 | 50 | 47 | 46 | 190/200 | +1.5 [−2, +5] |
| [W8](../examples/edge_eval/changes/w8.json) | 49 | 49 | 47 | 45 | 190/200 | +1.5 [−1, +4] |
| [Dynamic](../examples/edge_eval/changes/dynamic.json) | 35 | 45 | 43 | 22 | 145/200 | −21 [约 −28, −14] |

只看初值、控制器和第一帧指纹都相符的记录，Head 与 FP32 分别 185 和 182（195 对），W8 为 186 和 183（196 对），Dynamic 为 141 和 182（195 对）。前两项各多 3 局，仍不能断言更准确。完整证据留在配对 CSV 中。FP32 回放数值很接近依然可能在数百步后分叉，应复核误差放大、重置差异和实际部署环境。

## 4　怎么换一台机器重复

```bash
source env.sh
# 只测当前已有的图。每个配置保留分位数和原始 150 次测量
DEVICES=cpu THREADS=8 WARMUP=20 N=150 bash scripts/benchmark.sh runs/my_latency
DEVICES=cuda THREADS=8 WARMUP=20 N=150 bash scripts/benchmark.sh runs/my_latency
python scripts/latency_report.py --source runs/my_latency --out runs/analysis/my_latency.csv

# 在新目录导出并用 424 个重规划画面复核
python scripts/export_edge.py --out runs/my_edge --threads 4
GRAPH_DIR=runs/my_edge WORKERS=5 EVAL_THREADS=3 EPISODES=5 bash scripts/test_portable.sh runs/my_edge_eval
```

在只有 CPU 的平台可以只做第一行测速。后面的统计脚本要求 CPU 和 CUDA 数据都齐全。`test_portable.sh` 还需要可用的仿真渲染环境。若只想检查已录制的视频输出，用第 1 节的回放包。若改成自己的小模型，导出时加 `--checkpoint runs/atc_b128/step_005000.pt` 并使用新输出目录，不能沿用其他权重的文字条件或归一化量。

## 5　算一遍真实控制预算

20 Hz 表示控制周期为 50 ms。用这台机器的 seqGRU 像素到动作 p95=18.94 ms 估算，若每个周期都要更新，理想预算剩 31.06 ms 给未计时的其他阶段。p95 不能相加当成严格最坏值。若每块 16 步都执行完，前向开销平均很低，但场景在第一步后改变，策略可能近 800 ms 才使用下一次新观测。对照 [K=4、8、16 实验](05-results.md)。

到工位应记录曝光、中间层收到图、得到状态、输出动作、发出、接收、达到目标六类以上的时间点。队列变长时还要知道旧动作是被丢弃、覆盖还是仍会执行。单独记录时钟源、掉帧、冷启动、温度与负载变化。用录像与实际位置验证命令是否按期生效。软件计时不构成独立的安全保护，工业试验方法见[工位验收](12-industry.md)。

## 6　亲手部署本机训练的 8 查询模型

另一个可直接解压使用的包是 [paper8-010000-cpu.zip（需本地生成）](../RESOURCES.md)，约 50.25 MB，含两个版本的图。这里使用[本机第 10,000 步权重（需本地生成）](../RESOURCES.md)，便于与[图 2 的图块实验](18-attention.md)对照。查表语言主干由 40 条提前计算的向量代替，仅支持对应英语指令。解压后在包的目录内运行 `uv venv --python 3.11 .venv`、`uv pip install --python .venv/bin/python -r requirements.txt` 和 `.venv/bin/python check.py`。

固定[同样 424 组重规划画面](../examples/edge/paper_010000/audit.json)，用本机 8 查询 PyTorch FP32 输出作参考。下面是图转换测试，不能拿这张表代替重新执行策略的闭环成绩。

| 图 | 大小，十进制 MB | 反标准化动作平均绝对变化 | 夹爪翻号 / 6,784 |
|---|---:|---:|---:|
| FP32 | 41.99 | 0.00000025 | 0 |
| 只量化动作头 | 31.61 | 0.002302 | 6 |
| W8 存储 | 11.55 | 0.003904 | 36 |
| 动态量化 | 11.71 | 0.058859 | 436 |

[独立虚拟环境（需本地生成）](../RESOURCES.md)只用了包内的两张图、黑碗的五个重规划输入和原生模型重新生成的期望输出。80 个夹爪决策在两张图中都没有翻号。上面的 6,784 个检查却发现了 W8 问题。**小冒烟测试能证实文件可以用，大范围测试才比较容易找出少见差异。** W8 的翻号数量也随训练权重变化，不能把 seqGRU 的 7 次当成本机 8 查询的结果。

```bash
source env.sh
python scripts/paper_bundle.py --check --step 10000
python microvla/edge.py runs/edge/paper_010000/fp32.onnx runs/pilot/spatial_00_00.npz
# 对其他不可变快照也可使用同一导出程序，在新目录生成四张图
python scripts/export_edge.py --checkpoint runs/atc_b128/step_010000.pt --out runs/my_8q_export --threads 3
```

黑碗录像的动作来自公开 seqGRU，本包的 8 查询模型只在相同观测上计算自己的动作。不能据此声称黑碗录像由这份权重执行。
