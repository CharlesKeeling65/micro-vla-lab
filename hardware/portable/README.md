# 可搬走的双摄推理练习

`seqgru-cpu.zip`（需自行生成） 是本地实验用的 CPU 回放包，解压后使用。包含 FP32 和 W8 存储两张 ONNX 图、40 条文字的预计算特征、黑碗任务记录和 `edge.py`。它适合在有 Python 3.11、足够内存和 ONNX Runtime CPU 支持的电脑上试用。安装 Python 包可能需要网络，推理只读本地文件。当前验证平台为 Linux x86‑64。未验证 ARM、手机、NPU 或微控制器。

在解压出的 `seqgru-cpu` 目录执行，或在本项目用 `python scripts/edge_bundle.py --check` 复核现有压缩包。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python check.py
.venv/bin/python edge.py fp32.onnx example.npz
.venv/bin/python edge.py w8.onnx example.npz
```

输出是仿真策略反标准化后的 16×7 动作，首行会打印。夹爪限幅、符号和机器人控制器未包含在图内。这里只能回放或调用函数，**不能把这 7 维输入写到实体机械臂**。`w8.onnx` 对矩阵权重按通道存为 8 位，加载后仍以浮点计算。体积变小与执行速度是两项指标。

模型接受两路竖直方向已校正的 RGB、一个固定英语指令和 8 维仿真状态。图像是 `uint8`，顺序为桌面、手腕，形状 `(2,H,W,3)`。外部相机中心保留 90% 边长，手腕全图。状态顺序为末端位置、轴角、两个夹指位置。其他文本会明确拒绝，不尝试近似匹配。想看所有已缓存文本，可以在当前环境执行 `python -c "import numpy as np; print(np.load('text.npz')['labels'])"`。

## 来源与适用范围

- 公开 [Ngseo/microvla-seqgru-libero](https://huggingface.co/Ngseo/microvla-seqgru-libero/tree/82c7512f17e6f25d7f23832c10d9251890f02d15) 权重。上游模型卡标为 MIT，保留了原卡 `UPSTREAM.md`。这是 16 个查询加双向 GRU 的后续模型，与四页工作坊论文中 8 个查询和静态均值有区别。
- 本项目重建 PyTorch 前向、预计算 40 个语言条件并转换 ONNX。`card.json` 给出来源摘要、模型配置、输入归一化、各文件大小和 SHA‑256。上游权重、语言嵌入和仿真资产保留各自许可，此本地练习包不附加开放再分发授权。
- `example.npz` 是本机 LIBERO 仿真的双摄记录。回放能检查图的输出、数值差异和拒绝未知文字的行为。不能用于证明自己的相机、控制器、真实物体与这个任务有相同输入分布。
