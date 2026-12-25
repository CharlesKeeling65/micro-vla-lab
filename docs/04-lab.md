# 本机实验室 · 从 uv 到完整闭环

> **公开课**　[资源与复现说明](../RESOURCES.md) · [在线实验台](../index.html)。文中的“本机”指实验环境。运行 `runs/` 下的示例需按步骤另行生成，网页内的仿真快照与汇总可直接查看。

[课程入口](../README.md) · [先看视频](00-first-hour.md) · [实验结果](05-results.md) · [论文差异清单](03-paper.md) · [单卡研究](13-frozen.md)

首次执行先看[资源说明](../RESOURCES.md)，运行 `bash scripts/bootstrap.sh` 建立环境、取得默认权重和模拟器。下文中的 `runs/` 文件需要按步骤自己生成，网页展示的选摘在 `examples/`。D 至 H 是需要重新训练或大量评测时用的。所有命令在项目根目录的 Bash 执行。没有机器人不会影响前几课。这里的“完整闭环”专指 4 个指定套件、40 个任务、各 50 个初始状态的仿真。训练某个检查点、复算完整评测、复现原论文指定模型的训练是三个不同目标。

## A　进环境，检查能否计算

```bash
# 在解压或克隆后的项目根目录运行
source env.sh
python scripts/doctor.py
python -m pytest -q
```

`source` 的作用是把本终端的 Python 指向项目 `.venv`，同时设置包路径、LIBERO 配置、缓存和无窗口渲染环境。新终端重新执行。若要让 GPU 检查失败就退出，加 `--require-cuda`。普通 CPU 会话可以先做数组、测试和录像回放。检查当前 Python 和依赖，可以执行 `which python` 和 `uv pip check --python .venv/bin/python`。

| 项目 | 本机可核查值 | 对选择的影响 |
|---|---|---|
| 操作系统与处理器 | Linux x86-64，Xeon | 适合离线解码、多个 CPU 小策略、分任务仿真。普通笔记本从单进程开始 |
| 显卡 | Quadro P5000，计算能力 6.1，16 GB 级 | 实际跑通 FP32 前向和反传。此处没有假定 BF16 或新一代融合注意力可用 |
| 虚拟环境 | uv 0.6.6 管理 Python 3.11.11，PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、NumPy 1.26.4 | [输入依赖](../requirements.in) 与 [全部固定版本](../requirements.lock) 分开 |
| 模拟器 | MuJoCo 3.2.6、robosuite 1.4.1、[LIBERO 固定提交](../sources/libero-commit.txt) | 初始文件和控制器实现会改变结果 |
| 部署与真实记录 | ONNX 1.19.1、ONNX Runtime 1.24.4、PyArrow 18.1.0 | 用 CPU 重放关节示范或便携图 |

核查文件 [机器环境（需本地生成）](../RESOURCES.md)、[离线依赖检查，124 个包（需本地生成）](../RESOURCES.md)、[权重版本和哈希](../sources/weights.lock.json)。GPU 的 CUDA 版本这里指 PyTorch 所带运行时。`nvidia-smi` 顶部显示的版本有不同含义，能打开工具还不能替代张量前后向测试。

### 逐格学一遍

[零显卡练习](../notebooks/basics.ipynb)有 14 个代码单元。用随课程提供的 NPZ 和 CSV，重建 80 步控制量，手算查询、掩码损失和时间对比，再从 18,000 行记录重算 JEPA 式辅助预测的净增益。只安装 NumPy 和 Matplotlib 也可以在项目根目录执行 `python notebooks/basics.py`，逐次关闭图窗继续运行。

[模型实操](../notebooks/practice.ipynb)有 15 个代码单元，已经在项目 Python 上从头执行。看中间特征形状、重新跑 CPU 前向、给示范尾部加掩码、训练最小动作头、计算对比损失，以及重算真实关节示范与特征预测误差。公开版不附带输出。打开后选择 `.venv/bin/python`，按 Shift + Enter 逐格运行。

[按小节准备练习册资源](../RESOURCES.md)，或直接运行 `python scripts/first_steps.py`。公开版练习册由分格源码重建，输出留空。

## B　一次推理与一次闭环

先读 [第一小时](00-first-hour.md) 的录制 NPZ。下面先直接读固定文本表和 CPU 图，再在模拟器跑一次。可以只做第一条。

```bash
source env.sh
python microvla/edge.py runs/edge/compare/fp32.onnx runs/pilot/spatial_00_00.npz
python scripts/evaluate.py --suites spatial --tasks 0 --episodes 1 --device cuda --video 1 --out runs/my_first_lab
python scripts/summarize.py runs/my_first_lab
```

第一条要先完成[端侧导出](09-deployment.md)，使用的是录像里某个时刻的前向，输出右侧应为 `(16, 7)` 和第一行原始动作，还没有 `clip` 和夹爪符号化。第二条每次把动作真正交给仿真环境，所以会出现新画面，保存 JSON、双路 MP4、NPZ 和 `protocol.json`。模拟器以目标谓词判断成功，超过上限不成功则计失败。`--device cpu` 只切换神经网络，图像渲染仍要可用。无 NVIDIA EGL 时可尝试本机 Mesa 软件路径。

```bash
source env.sh
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  python scripts/evaluate.py --device cpu --episodes 1 --video 1 --out runs/my_mesa
```

### 怎样一行一行追代码

1. [任务接口](../microvla/sim.py) 的 `task_env` 根据套件和任务号拿初始状态、物体任务和文本。`reset_task` 静置 10 步。把 `state_vector` 的 3+3+2 逐项标出来。
2. `cameras` 把本版本仿真相机图旋转 180°。[图像处理](../microvla/data.py) 将外部相机中心裁到边长比 0.9，腕部保留全幅，PIL 双线性至 224²，再按 ImageNet 统计标准化。示范 JPEG 已经是正向，不能再转一次。SO‑101 记录也不沿用这次翻转。
3. [视觉塔](../microvla/vision.py) 的两个视角复用一套权重，先组为 2B 再还原。跟进 [模型](../microvla/model.py) 的 `embed → features → head`。输入固定时文字只需计算一次。
4. [闭环](../scripts/evaluate.py) 的 `rollout` 读取一块预测。训练目标标准化过，执行前恢复 `z × std + mean`。`command` 截断至仿真输入区间，夹爪非负取 +1。默认 K=16，连续执行整块，再用新视图预测。K 若改为 4，仍然预测 16 行，但只执行前四行。
5. `summarize.py` 核对任务 ID、终止条件、动作步数和规划次数。角色互换或错指令试验保留了原任务判据，要区别于真的更换目标。

## C　复核 2,000 回合

先用下方的评测命令生成单回合原始 JSON，再按你的输出目录名复算。想读已有统计，运行 `python scripts/first_steps.py`。使用 `--peek` 不写回任何结果。`--check-full` 要求每套件 10 任务 × 50 不重复的起点齐全。

```bash
source env.sh
for run in full seq_nocrop big big_nocrop; do
    python scripts/summarize.py runs/$run --check-full --peek
done
```

重新跑时选择新路径。下例演示小模型与大模型各一组。5 是并行进程数，不是批大小。显存不够时降到 1。大模型每进程会单独加载权重。相同目录只补缺少的回合。改变权重、图像裁剪或提示等要换目录。

```bash
WORKERS=5 bash scripts/full_eval.sh runs/repeat_seq --device cuda --crop .9
WORKERS=5 bash scripts/full_eval.sh runs/repeat_big --device cuda --big --crop .9
WORKERS=5 bash scripts/full_eval.sh runs/repeat_seq_full_view --device cuda --crop 1
python scripts/compare.py runs/repeat_seq runs/repeat_seq_full_view runs/analysis/my_crop
```

`--sparse-render` 是课程加速选项。跳过开环期间策略不会读到的中间两路 RGB 渲染，保留物理步和重规划前的渲染，用于低预算对照。录制视频的回合会保留所有渲染。论文关联的四组完整权重评测都不启用。8 个起点的[先导对比](../examples/analysis/sparse.csv)结果和步数相同，无法由此保证所有环境、显卡和回合都逐像素相同。

**断点复核**　新评测默认 `--reset-order sequential`。如果跳过回合，仍顺序调用缺失的 reset 以推进随机数。`--reset-order local` 则从这次调用的首个待跑回合开始重置。过去的评测目录保留原有逻辑。新记录还给出初始文件、控制器参考值和静置后观测的 SHA-256。`compare.py` 同时核算相同编号与完全相同初始指纹的子集。见[抽屉再现](05-results.md)。

## D　数据怎样变成训练样本

[公开数据](https://huggingface.co/datasets/openvla/modified_libero_rlds/tree/6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551)是整理过、去掉空动作的版本。105 个文件共 10,230,690,878 字节，内含 96 个 TFRecord 分片。读取时核对 LFS 大文件 SHA-256 或普通文件 Git 对象标识。`scripts/index_data.py` 从原始分片建立两路 JPEG 的位置索引，保留原文件，按需解码。

| 套件 | 示范轨迹 | 帧 | 它主要改变什么 |
|---|---:|---:|---|
| Spatial | 432 | 52,970 | 空间关系 |
| Object | 454 | 66,984 | 物体身份 |
| Goal | 428 | 52,042 | 任务目标 |
| LIBERO-10 | 379 | 101,469 | 较长任务 |
| 合计 | 1,693 | 273,465 | 40 个任务 |

训练与验证按**整条示范**划分，种子 2026，每任务抽 3 条做验证，训练 1,573 条、253,552 帧，验证 120 条、19,913 帧。主训练另用 `--split all`，因此只能报告训练分布内的离线误差。闭环固定的是模拟器初始文件，和这些示范不是同一个分母。见[数据概览](https://huggingface.co/datasets/openvla/modified_libero_rlds/tree/6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551)。

```bash
source env.sh
python - <<'PY'
from microvla.indexed import Index, Examples
idx=Index()
row=Examples(idx, 100, mode='atc', split='train', seed=0)[0]
for k,x in row.items():
    print(k, getattr(x,'shape',x))
print('同一轨迹',idx.episode[row['time']])
print('指令',idx.labels[row['label']])
ep=idx.episodes[0]
target,valid=idx.target(ep['start']+ep['length']-3)
print('末尾只剩 3 步',valid.astype(int))
PY
```

ATC 的 `images` 单样本为 `[2,2,224,224,3]`，第一维为锚点和正例，第二维为外部和腕部相机。另有目标 `[16,7]` 和 16 位掩码。当前实现从同一轨迹 ±8 个非相同步号取一个正例，动作监督只加在锚点。训练抽样是按帧有放回，长轨迹权重因此更大。未见示范和未见任务不是同一概念。

## E　先故意学过头，再学会识别它

从固定的 8 个训练锚点中有放回地抽 8 个，重复 200 个优化步骤。下列指令使用 CPU。已有数据可直接读结果，无需重跑。

```bash
source env.sh
OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 python scripts/train.py \
  --mode bc --out runs/my_overfit --batch 8 --memorize 8 --steps 200 --warmup 10 \
  --workers 0 --val-every 50 --val-size 64 --save-every 100 --log-every 20 --device cpu
python scripts/offline.py runs/my_overfit/model.pt --stride 16 --batch 16 --workers 0 --threads 5
```

| 读数 | 本机结果 | 说明 |
|---|---:|---|
| 初始 `memorized_l1` | 0.9231 | 从相同 8 个锚点抽 64 次做固定检查 |
| 第 50 / 100 / 150 步 | 0.1060 / 0.0517 / 0.0193 | 梯度、更新和标签足以让模型记住这一小集 |
| 第 200 步 | 0.00848 | [训练日志（需本地生成）](../RESOURCES.md)，这一轮约 164 秒 |
| 120 条验证示范，每条步长 16 | **0.98674** | [未见轨迹（需本地生成）](../RESOURCES.md)，1,297 个锚点、19,913 个有效时间行 |
| 对这些锚点总猜训练集均值 | 0.71302 | 标准化空间预测 0 的常数基线 |

更小的 `memorized_l1` 与更好的控制没有必然关系。这道实验的目的，是在正式训练前排查参数是否参与更新、数据与标签是否对齐、目标标准化和掩码是否失效。它只能排除部分错误。**通过过拟合检查后换新模型和整轨迹划分。**

## F　一次真实训练更新里面发生了什么

```bash
source env.sh
python scripts/train.py --out runs/my_atc --mode atc --steps 120 --batch 8 \
  --warmup 10 --val-every 40 --val-size 64 --save-every 60 --device cuda
```

本机先导记录见 [120 步（需本地生成）](../RESOURCES.md)，固定 64 个验证锚点的 L1 从 0.9232 降到 0.7015。这次训练约 31.5 秒，输入批量和预热不同，不宜拿单次秒数直接外推论文。`model.pt` 用于推理，`resume.pt` 多了优化器和对比投影的状态。`metrics.jsonl` 每行是一条 JSON，`config.json` 固定主要训练参数。若要有意练习断点，第一次加 `--stop-at 60`，第二次移除这个参数并加 `--resume`，总计划仍是 120 步。

1. 从训练池按确定的样本序号抽锚点和同轨迹正例。`seed` 和全局样本序号决定抽样，多进程数变化不会把正例换成其他轨迹。
2. 组装 8 个锚点 × 2 时刻 × 2 相机。不会在轨迹末尾借用下一条轨迹的动作。
3. 经过共享视觉、文本查询和状态融合，得到 `[8,2,1600]`。动作头只吃 `[:,0]`，输出 `[8,16,7]`。比较标准化后的目标，掩码只让有效时间参与。
4. 投影头将两组条件映到较小空间。每行的匹配正例在对角线，其余列为批内负例。对称交叉熵取两个方向平均。小批量中很相似的动作可能被误当成负例。
5. 把动作 L1 与加权对比损失相加，反传、检查非有限数、裁剪梯度，通过 AdamW 更新。视觉学习率 10⁻⁵，其余 10⁻⁴。部署不带对比支路。

如果想看代码的最小单元，顺着 [train.py 入口](../scripts/train.py) 的 `run` 进入 [损失与缓存](../microvla/train.py)，先给 `masked_l1` 和 `info_nce` 写手算数据，再读[测试用例](../tests/test_method.py)。

### 小显卡如何保住对比学习的负例

设 batch=128。普通梯度累积 16 次 batch=8，每次 InfoNCE 只有 7 个其他候选，实际 softmax 分母已经改变。这里另外实现了两种梯度重算。

| 方法 | 如何省显存 | 本机 FP32 训练实测峰值，MiB |
|---|---|---:|
| `CACHE_SLICE=8` | 无梯度分片收集全部条件，计算一次全局损失，再分片重算视觉并反传条件梯度 | 约 1,200 |
| `CACHE_SLICE=16` | 同上，分片更大 | 约 2,201 |
| `CACHE_SLICE=64` | 全局仍有 128 对 | 约 8,203 |
| `CACHE_SLICE=0 CHECKPOINT_BLOCKS=4` | 全批训练，反传时重算最前 4 个视觉块 | 约 11,711 |

打开[训练与部署](../index.html#train)中的“小显卡能跑多大的批量”，填入可分配给活动张量的空间。单个更新训练 128 对，所以 2,000 次更新一共抽取 256,000 个锚点。按本机分片 16 的这一段实测 37.82 锚点/秒作假设，约需 1.88 小时。全批重算前 4 个块的长段约 66 锚点/秒，同样步数约 1.08 小时。它们处于不同阶段，并行负载与数据进程配置不同，只能用来安排试跑。

数字为 `torch.cuda.max_memory_allocated`，不含完整 CUDA 上下文、内存池预留、桌面和其他进程。不能据此承诺恰好同容量的卡一定能跑。当前编码器没有 Dropout、随批量改变的归一化或前向随机过程。CPU 测试比较了整批和分片的参数梯度，相对 L2 差约 1.22×10⁻⁷，另测过 4 层激活重算。训练有随机层或微批统计时不能照搬这个等价关系。改变计算顺序可能使浮点轨迹不同。

## G　消融、长训练与恢复

六组小预算消融固定种子和锚点。不要把它们当成 400k 步表 I。默认每组 2,000 次更新，batch 8。`offline.py` 按完整的留出轨迹逐帧计算，包含尾部有效行。闭环先各取 40 个起点，初步查看是否已经学会控制。

```bash
source env.sh
STEPS=2000 BATCH=8 SEED=0 bash scripts/ablate.sh runs/my_grid
python scripts/offline.py runs/my_grid/*/model.pt --device cpu --workers 0
for m in bc bc_aug same simclr tcn atc; do
    WORKERS=5 bash scripts/full_eval.sh runs/my_grid_eval/$m --checkpoint runs/my_grid/$m/model.pt \
        --device cuda --episodes 1 --crop .9 --sparse-render
done
```

主训练采用四套件全部示范，batch=128，余弦总计划 400,000 步、预热 4,000。每 500 步原子写入最近的训练断点，另外保留第 1,500 步和每 5,000 步的推理文件。精确进度用日志和检查点里的 step 核验。以下命令分为**从头练习**和**接着现有训练**。避免在已有进程写入的目录再开一个训练进程。

```bash
# 在新目录先学 100 步，仍然保留原 400k 的学习率日程
STOP_AT=100 CACHE_SLICE=16 DATA_WORKERS=4 bash scripts/paper_train.sh runs/my_b128
# 只读最近一次成功落盘的进度
python - <<'PY'
import torch
x=torch.load('runs/atc_b128/resume.pt',map_location='cpu',weights_only=True)
print(x['step'],x['training']['steps'],x['training']['batch'])
PY
```

本课程本轮把训练预算定为 **40,000 步**，占原计划的 10%。`STOP_AT` 是累计更新次数。最后一步仍接近学习率高点，不能把日程缩成 40,000 步余弦退火再与这次直接对照。下列命令可用于重建或从原目录的 `resume.pt` 接续。确保目录没有其他写入者。显存紧张时改用 `CACHE_SLICE=16 CHECKPOINT_BLOCKS=0`。不要修改同一实验的学习率、split、seed 或 batch。

```bash
STOP_AT=40000 CACHE_SLICE=0 CHECKPOINT_BLOCKS=4 DATA_WORKERS=6 \
  bash scripts/paper_train.sh runs/atc_b128
```

达到计划的 40,000 步后，下面的第一行只在 CPU 恢复、核验，并另存一份 `resume_040000.pt` 和 JSON 摘要。第二行读取同一份文件重新核验。程序比对推理与续训文件中 281 个策略张量的值，恢复 4 个投影头张量和共 285 组优化器状态，核查两个学习率、步数、有限值与张量形状，另外核对恢复后两个样本的双摄、标签、掩码和时序位置，并做无更新前向。复现依赖原始索引、Theia 与固定词表，跨设备不保证逐位相同。

```bash
source env.sh
python scripts/preserve.py --step 40000 --save
python scripts/preserve.py --step 40000
```

**如何理解文件**　`step_040000.pt` 用于评测与导出。`resume.pt` 还包含 AdamW 的矩与投影头，是训练脚本默认读取的文件。额外快照防止继续训练时被新步数替换。保留一份独立介质备份更稳妥。将来如果决定续训，在确定写入目录后显式设置新的累计目标，例如 `STOP_AT=40500` 表示另外 500 步。省略 `STOP_AT` 时，课程脚本默认上限为 40,000 步。学习率日程仍用 400,000。对已达上限且完好的恢复文件重复运行时，程序只加载模型和优化器，提示没有剩余更新。

**本次恢复验证。** 本轮已经在 40,000 步停下。总调度 400,000 步，实际训练 5,120,000 个锚点。每个锚点还取同轨迹的另一时刻，每个时刻有两路图像。这里按样本计是 20,480,000 张图像，包含重复抽样与增强。原始示范仍为 273,465 帧。五段训练计时合计 21.68 小时（按各段日志的 elapsed 累加）。峰值张量分配 11,711 MiB。用同一路径计时到最后一条训练日志，不包含进程间空档、最后保存和另计的仿真评测。

在持续训练时修改了 Bash 启动脚本，早先启动的进程在 Python 保存完毕之后读到了修改后的命令片段，最终返回 127。核验保留了原始日志。40,000 步只出现一次，未执行更高步数的更新。推理文件和带优化器文件的 281 个张量一一相等。已将长命令和退出语句放入同一 Bash 代码块，在独立目录加载验证，收到 `No remaining updates at step 40000.`，进程返回 0，前后推理和续训文件的字节没有变化。平时也应避免在长训练过程中修改正在解释执行的脚本。

**在新目录验证恢复。** 有了上述额外快照后，可以把默认工作文件 `resume.pt` 换成冻结的那一版，并在独立目录重新核验。下面的命令不训练，也不覆盖任何已有目录。该位置需要约 180 MB 可用空间。

```bash
python scripts/preserve.py --step 40000 --copy-to runs/atc_from_40000
```

新目录只有同一步推理文件、工作用的 `resume.pt`、超参数与来源校验记录。历史日志、旧检查点和评测仍留在原目录，数据与预训练资源沿用本项目的共享路径。日后如果确实决定再训练，把训练命令的输出目录设为这个新目录，并显式指定新目标。只需要核对原来结果时不需要创建新目录。

完成一次真正的新训练还需要保留预训练资源、数据索引及其引用的 96 份原始数据。单独的 `step_040000.pt` 只存推理所需的模型部分，仍需要外部词表。把 `resume_040000.pt` 与模型、配置、索引和上游文件清单放在一起，后续才能检查环境是否变化。

原作缺失的参数和模型差异见[论文精读](03-paper.md)。评测必须指向一份不会被训练进程替换的文件。取 `step_005000.pt` 可以有意观察早期策略。

```bash
WORKERS=5 bash scripts/full_eval.sh runs/my_trained_eval --device cuda \
  --checkpoint runs/atc_b128/step_005000.pt --episodes 2 --video 0
python scripts/summarize.py runs/my_trained_eval --peek
```

### 从空目录独立复核自己的训练曲线

在下面 H 节的环境、数据与检查通过后，再按本节做第二次实验。`runs/my_study` 是一个新的实验根目录，放在原来的项目里面。主模型保存在它的 `atc_b128` 子目录。这里只练习保留一个早期检查点。已有课程结果时，无需开第二次训练。

```bash
source env.sh
STOP_AT=1500 CACHE_SLICE=16 DATA_WORKERS=4 bash scripts/paper_train.sh runs/my_study/atc_b128
WORKERS=2 bash scripts/study_eval.sh runs/my_study 1500
```

第一行训练命令仍用 400,000 步学习率日程，停在第 1,500 步。第二条读取固定的 `step_001500.pt`，用 CUDA 跑 40 个任务各 5 次，再对照 LIBERO 的指令逐行检查。读 `runs/my_study/analysis/replication_001500.json`，在 `curve → 001500` 看 `in_sample_l1` 和 `sparse → wins`。CSV 每行有步数、查询次数与三种初态指纹。无需为此额外跑作者的模型。

**若想重建整条曲线。** 仍在同一个独立目录运行。下列命令需要长期占用显卡。只想看现成结果的读者直接转到[第 5 章](05-results.md)。

```bash
STOP_AT=40000 CACHE_SLICE=16 DATA_WORKERS=4 bash scripts/paper_train.sh runs/my_study/atc_b128
python scripts/preserve.py --folder runs/my_study/atc_b128 --step 40000 --save
WORKERS=2 bash scripts/study_eval.sh runs/my_study 40000
```

`study_eval.sh` 只做评测。它会补齐截至给定步数的 200 回合抽查，并在第 25,000、35,000、40,000 步各做一次 2,000 回合的逐步渲染。全部是 9×200 + 3×2,000 = 7,800 条记录。重用起点不能增加独立样本数。可以在已有检查点处中断，按原命令复查。输出目录分别是 `checkpoints`、`local25`、`local_final`（35,000 步）和 `local40`。辅助的语言、压缩和时延实验另计。

本机第 1,500 步是一次分段训练的终点，因而当时保留了固定样本评测和推理快照。启动脚本后来增加 `--keep-at 1500`，确保从第 0 步直接运行到终点也能保存这两项。如果旧实验只剩第 5,000 步的快照，无法由它反推出第 1,500 步的权重。此时可以单独评测现有快照，并注明早期结果缺失。

只想复查已经生成的原始回合，可以运行 `python scripts/training_report.py --student-only --runs runs/my_study --through 40000`。它重新计算自己的曲线，不要求作者后续模型在另一台设备上得到与本机相同的分数。网站的 `scripts/check_tables.py` 使用整理后的 CSV 与汇总文件，可以完全离线运行。

## H　在新目录或另一台机器重建

以下是 Ubuntu x86-64 的重建路线。已有项目不必再次下载。`bootstrap.sh` 会在空目录内建立独立 `.venv`，从限定来源安装锁定版本，核验权重。脚本优先复用 x-cmd 共享仓库中**相同提交**的检出，其他情况在项目 `vendor` 下准备独立副本。不要把当前软链接原样当成便携依赖复制到没有共享库的新机器。

```bash
bash scripts/bootstrap.sh --all
source env.sh
python scripts/fetch_data.py --shards 0
python scripts/index_data.py
python scripts/doctor.py
python -m pytest -q
```

只想使用作者 seqGRU 时，`bash scripts/bootstrap.sh` 无需 `--all`，无须下载训练示范。要重建全部还需 [SO‑101 数据步骤](11-jepa-results.md)、[冻结缓存步骤](13-frozen.md)以及[官方 V-JEPA 2.1 源码与权重步骤](16-video.md)。只核对已有本机包与权重可用 `UV_OFFLINE=true bash scripts/bootstrap.sh --all --offline`。不要在训练时重建索引或替换缓存。

空间规划按项目实测规模预留。基础虚拟环境约 7 GiB，大模型训练检查点约 1.65 GB，RLDS 约 10.23 GB，SO‑101 录像约 0.75 GB、视觉缓存约 1.5 GB，另一个 LIBERO 冻结缓存约 10.9 GB，V-JEPA 2.1 的官方文件约 1.66 GB、五套池化特征合计约 0.31 GB，ESP32 工具链单独安装。缓存、不同训练和录像会继续增加。只读现有页、看视频无需重新取得这些材料。

| 遇到的现象 | 定位方法 |
|---|---|
| 导入时找不到 `microvla`、LIBERO 在询问数据目录 | 回到根目录 `source env.sh`，检查 `echo "$LIBERO_CONFIG_PATH"` 和 `.local/libero/config.yaml` |
| GPU 不可见 | 比较内核与用户态库，运行 `python scripts/doctor.py --require-cuda`。受限会话可能看不到设备 |
| EGL 错误或黑屏 | 分开排查推理设备与渲染设备，先测离线回放和 `scripts/check_sim.py` |
| 多进程数据读取报本地 socket 权限错误 | 训练和 offline 用 `--workers 0`，主训练用 `DATA_WORKERS=0` |
| `protocol.json` 不匹配 | 输出到新目录，保留上一轮参数与结果 |
| 图能跑但动作不对 | 先核实两路顺序、RGB、上下方向、中心裁剪、状态顺序、反标准化和夹爪约定 |
| 存储空间不足 | 先做录像、只读检查和小集过拟合。冻结特征和多种子实验是可选的独立研究 |

