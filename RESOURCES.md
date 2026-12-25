# 公开课的材料与复现范围

[进入互动课](https://charleskeeling65.github.io/micro-vla-lab/) · [总览](README.md) · [实验室](docs/04-lab.md) · [评测方法](docs/05-results.md)

网页中的“本机”指课程实验环境。文中提到“已下载”“已经完成”以及 `runs/` 等路径时，描述的是实验执行过程。仓库只带 `examples/` 快照和可公开的模拟画面。有些资源可能需要额外申请上游访问权限，尤其请勿把申请访问当成已经拿到数据。

## 从零运行

| 想做的事 | 需要准备什么 |
|---|---|
| 看回放、做图块遮挡、对比结果、查文献 | 完整下载仓库后打开 `index.html`。无需显卡或模型。重新编译使用 `python scripts/render.py`，依赖 Mistune 3 |
| 手算、复核数字 | `python3 scripts/first_steps.py` 可直接跑。第一小时中的黑碗 NPZ 在 [examples](examples/pilot/spatial_00_00.npz)，第一段预录轨迹使用作者后续公开的 seqGRU |
| 自己运行 seqGRU | 按 [README](README.md) 建立环境。`scripts/doctor.py` 只检查当前机器。软件模拟器仍需可用的 EGL。四个套件分别有 10 个任务。正式闭环完整评测见[第 04 章](docs/04-lab.md) |
| 8 查询训练与 Big BC | `bash scripts/bootstrap.sh --all`，随后 `source env.sh`。下载示范用 `python scripts/fetch_data.py --shards 0`，再运行 `python scripts/index_data.py`。原始示范约 10.23 GB，另留缓存、索引、模型与结果空间 |
| 想复核预先算好的统计 | [四套件汇总](examples/full/summary.json) · [裁剪配对](examples/analysis/seqcrop.csv) · [冻结实验](examples/analysis/frozen.csv) · [SO-101 比较](examples/analysis/fruit.csv) · [接触试验](examples/contact/summary.json) · [图块实验](examples/attention/scores.csv) |
| 采集前的练习 | `python3 hardware/recording_audit.py --demo clean` 读虚构的离线时序，无需设备。见[设备课](docs/08-hardware.md)。个人数据只留在 `data/` 下，不要将录像、环境配置或采集日志提交到公开分支。 |
| 零显卡练习 | [基础篇](notebooks/basics.ipynb)可在安装了 NumPy 和 Matplotlib 的 Python 内核中逐格执行。先下载整个仓库，仿真 NPZ 与两张 CSV 均随仓库提供。也可在根目录执行 `python notebooks/basics.py`。不需要模型下载。 |
| 进阶练习册 | [分格版](notebooks/practice.ipynb)从源码生成，不含已保存输出。第 1 节读取公开仿真快照，其后依次需要 seqGRU、一个 Spatial 示范分片和[第 11 章](docs/11-jepa-results.md)的迁移实验结果。按标题从所需单元开始，先执行环境单元 |
| 便携模型和 ONNX | 仓库不附带权重。按[第 09 章](docs/09-deployment.md)生成。本地生成的 `.onnx`、`.npz`、`.pt`、`.zip` 不应当作为源文件推送。复算 424 次规划需先生成 40 段 Big BC 仿真轨迹。少量尝试可用 `python scripts/export_edge.py --out runs/edge/demo --traces examples/pilot --samples 5` |
| SO-101 打印、ESP32 | 由[上游 CAD](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/STL/SO101)生成。用[第 15 章](docs/15-contact.md)的训练和 C 导出步骤在本地生成模型头文件与模拟输入，生成前不能直接编译。没有电机接口 |
| 真实水果示范、V-JEPA | 先按[第 11 章](docs/11-jepa-results.md)准备示范和冻结缓存，再读[第 16 章](docs/16-video.md)。这里提供汇总数字，未转发实物拍摄图像、特征或模型参数 |
| 完整运行日志、个别原始张量 | 用文中命令重新运行，日志与每回合原始文件只在实验执行端生成。不同驱动、渲染与浮点顺序会影响结果 |

`examples/` 中的表格和轨迹是不同实验的**选摘**。HTML 中的数值为交互显示做了精度取舍。图块和四分支页面提供对应案例的 JSON。`course/` 是网页源码，`index.html` 内嵌课程快照和脚本，PNG 与视频按需读取。`references/` 中的方案与摘要用于复核试验设计，没有经过外部预注册。请勿以资料更新时间推断数据采集时间。

## 外部项目

- 原论文见 [OpenReview](https://openreview.net/forum?id=hpx4c5nDsy) 与[作者主页](https://ngseo.kim/)。课程独立分析和实现，未附论文及第三方 PDF。文献索引包括预印本，不能当作同行评审或产品交付证明。
- 学习画面来自本项目运行的 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)、[robosuite](https://github.com/ARISE-Initiative/robosuite)、[MuJoCo](https://github.com/google-deepmind/mujoco) 与 [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96) 仿真。[LIBERO 上游许可](notices/LIBERO.txt) · [SO-ARM100 上游许可](notices/SO-ARM100.txt)。这里不分发仿真器代码或 CAD。本课程保留建模条件、相机位置和控制接口的区别。
- [模型修订与文件摘要](sources/weights.lock.json)、[官方 V-JEPA 2.1 源码](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812)、[LIBERO 演示](https://huggingface.co/datasets/openvla/modified_libero_rlds)、[SO-101 水果](https://huggingface.co/datasets/aaronsu11/so101_fruit)。各项目及数据依各自条款获取与使用，尤其要单独核查商业使用与再分发范围。
- 页面脚本没有外部统计、表单、登录或远程计算。主题、各章最近一次自测选项和阅读进度使用浏览器本地存储。站点托管由 GitHub Pages 提供，浏览器获取页面和站内资源会访问托管服务。另见 [GitHub 隐私声明](https://docs.github.com/en/site-policy/privacy-policies/github-general-privacy-statement)。离线打开本地文件无需访问托管服务，主动打开文献等站外链接会访问相应提供方。

学习代码及教学内容未额外授予统一开源许可证。第三方材料保留原有权利。研究结论只涉及各自的实验协议。
