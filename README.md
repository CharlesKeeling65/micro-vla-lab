# MicroVLA 实验课

**[进入交互课](https://charleskeeling65.github.io/micro-vla-lab/)　·　[逐章自测](https://charleskeeling65.github.io/micro-vla-lab/#quiz)　·　[第一小时](docs/00-first-hour.md)　·　[逐页精读](docs/03-paper.md)　·　[学习路线](docs/02-roadmap.md)　·　[文献表](docs/06-literature.md)**

让一只模拟机械臂找到黑碗，观察它什么时候闭合夹爪，再拆开视觉、语言和动作三个模块。这个中文研究项目围绕 [MicroVLA 工作坊短文](https://openreview.net/forum?id=hpx4c5nDsy) 展开，包含 21 章、110 项文献与资源、可回放的仿真轨迹、实验设计、实测对照和独立实现。与作者及所属机构无隶属关系。

[![一次重规划时的外部与腕部相机画面](docs/assets/trace/00-02.png)](https://charleskeeling65.github.io/micro-vla-lab/#replay)

**40,000 步实测**　独立实现已完成 [40 个任务 × 50 个起点](examples/local40/summary.json)，成功 1,801 次。可以从[长程失败回放](https://charleskeeling65.github.io/micro-vla-lab/#replay-mug)开始，点第 107、115、121 帧，分辨一个子目标何时失效。再看[三次完整评测](https://charleskeeling65.github.io/micro-vla-lab/#results)和[逐行数据](examples/analysis/training.csv)。

## 三种起点

1. **只想看懂 VLA**　打开[回放](https://charleskeeling65.github.io/micro-vla-lab/#replay)，跳到第 42 步，看模型在第 32 步就规划好的第 11 个动作。能运行 NumPy 的读者可下载整个仓库，做[零显卡练习](notebooks/basics.ipynb)，只需 NumPy 和 Matplotlib 就可以重建控制序列并核查成功次数。再用[算一次前向](https://charleskeeling65.github.io/micro-vla-lab/#forward)把同一份观测交给不同权重，算出夹爪指令。在[图块遮挡](https://charleskeeling65.github.io/micro-vla-lab/#attention)里点一次腕部画面。
2. **想用小显卡做研究**　先读[单卡对照](docs/13-frozen.md)、[JEPA](docs/10-jepa.md)、[视频教师](docs/16-video.md)与[四种未来](docs/14-branches.md)。比较预测误差和真正完成任务的次数。可以在[视频与历史实验](https://charleskeeling65.github.io/micro-vla-lab/#video)中切换训练示范数和任务，复算[真实录像的误差](docs/19-motion.md)与[2,400 回合仿真结果](docs/20-history.md)。
3. **想搭实体系统**　先体验[相机移动 15 毫米](https://charleskeeling65.github.io/micro-vla-lab/#contact)的后果。再读[成本与标定](docs/08-hardware.md)、[端侧推理](docs/09-deployment.md)、[无电机的 ESP32 练习](docs/15-contact.md)和[工业验收](docs/12-industry.md)。没有在物理机械臂上验证本项目的控制策略。切勿将仿真指令直接发往实体。

## 各个成功率怎样理解

| 策略 | 协议 | 结果 |
|---|---|---|
| 原论文的 8 查询静态文本版本 | 论文报告的 LIBERO 四套件 | 90.2%，未核实同版主权重和完整训练细节 |
| 作者后续的 [seqGRU](https://huggingface.co/Ngseo/microvla-seqgru-libero) | 重建推理，每组 2,000 回合 | [外部相机裁剪 94.00%](examples/full/summary.json)，[全图 93.45%](examples/seq_nocrop/summary.json) |
| 作者公开的 [Big BC](https://huggingface.co/Ngseo/microvla-bigmodel-400k) | 同一套评测器 | [裁剪 91.35%](examples/big/summary.json)，[全图 94.65%](examples/big_nocrop/summary.json) |
| 课程独立实现的 8 查询策略 | 用 Theia 初始化，独立训练 | 第 25,000 步[1,816/2,000，90.80%](examples/local25/summary.json)，第 35,000 步[1,802/2,000，90.10%](examples/local_final/summary.json)，第 40,000 步[1,801/2,000，90.05%](examples/local40/summary.json)。[实测与限制](docs/05-results.md)，未完成与原文等价的 400,000 步训练 |
| 第 40,000 步语言检查 | [每组 200 次，K=16](https://charleskeeling65.github.io/micro-vla-lab/#train) | 原指令 187，换任务指令 17，单词倒序 181。静态词均值难以区分主客体 |
| 第 40,000 步部署检查 | [CPU 上的四种图](docs/09-deployment.md)，每组 200 次 | FP32 187，只量化动作头 175，W8 存储 182，动态量化 132。文件体积、时延与成功率需分别测量 |
| 第 25,000 步受控延迟 | [CPU 仿真，每组 200 次，K=12](https://charleskeeling65.github.io/micro-vla-lab/#timing) | 新鲜输入 178，只有腕部图像晚 200 ms 时为 113，全部晚为 97，按时间跳行 173。不能作为真机操作依据 |
| 冻结视觉的三种训练目标 | [三种子，每任务 50 个起点](docs/13-frozen.md)，每组 6,000 次 | [BC 79.53%、时间对比 80.03%、预测未来 80.55%](examples/analysis/extended.json)。区间仍含零 |
| 语言、表征和控制实验 | 教学对照及迁移研究 | [物理仿真](docs/15-contact.md)、[指令顺序](docs/17-roles.md)与[真机数据离线评测](docs/11-jepa-results.md)分开解释 |

## 三分钟算一遍

下载完整仓库后可直接打开 `index.html`，无需服务器。也能用 Python 3.11 的标准库逐项验证回放和成功率。前两条只用标准库。第三条通过 uv 准备 NumPy，从仿真记录复算动作索引和夹爪切换点。三条均无需模型权重。

```bash
python3 scripts/first_steps.py
# 再从 CSV 逐行检查训练种子、起点编号和两边都成功的次数
python3 scripts/check_tables.py
uv run --no-project --python 3.11 --with numpy==1.26.4 python scripts/first_steps.py --arrays
```

## 开始训练

在 Linux x86-64 上从项目根目录运行。下面的 `bootstrap.sh` 会通过 uv 建立项目环境，下载锁定版本的依赖、外部仿真仓库、POTION 和 seqGRU。先了解[依赖与资源边界](RESOURCES.md)。按需要选择附加下载。

```bash
bash scripts/bootstrap.sh
source env.sh
python scripts/doctor.py
python -m pytest -q
python scripts/evaluate.py --device cuda --suites spatial --tasks 0 --episodes 1 --video 1 --out runs/my_first
```

有 CPU 软件渲染的读者参阅[实验室 B](docs/04-lab.md)。使用新的输出目录，`examples/` 是课程快照，`runs/` 是自己运行时生成的结果。进阶[练习册](notebooks/practice.ipynb)需要按各节恢复指定数据与策略。想编辑站点时可修改 `docs/` 和 `course/`，再用 `python scripts/render.py` 重建。网页沿用已审核的测量快照。

## 来源与界限

[原论文条目](https://openreview.net/forum?id=hpx4c5nDsy)　·　[作者主页](https://ngseo.kim/)　·　[BibTeX](references/microvla.bib)　·　[RIS](references/microvla.ris)　·　[实验模板](references/experiment-template.md)　·　[资源范围、隐私与许可](RESOURCES.md)

当前可核验的是 RSS 2026 Lab to Production Workshop 的版本。学习时请区分原论文报告、作者后续模型、课程重建和教学性实验。这里不提供论文原件、上游权重、数据集、个人工作区、实机录像或固件。
