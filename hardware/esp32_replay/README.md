# ESP32-S3 上的一张图、两次自测

> 公开版为源码。先按[接触实验](../../docs/15-contact.md)训练并导出头文件，才可执行下方命令。

这里验证的是第 15 课专用的 5,035 参数 SO‑101 抓放学生。输入是保存在只读区的一张 MuJoCo 俯拍图和两个固定命令 ID，输出是九个模拟关节关键点数值。没有 Wi-Fi、串口收令、相机或舵机驱动。日志经标准输出发送。**切勿将九个输出直接接入电机。** 这套代码没有校准、范围检查、异常停机或实物防护，不能部署为运动控制器。

## 1　在电脑上 10 秒看完

解开 `esp32_replay.zip` 后进入 `esp32_replay`。若在完整课程目录，先运行 `cd hardware/esp32_replay`。只要 C99 编译器和数学库，不需要 Python 或 GPU。

```bash
cc -std=c99 -O2 -ffp-contract=off -Wall -Wextra -Werror -Iinclude \
    src/pick.c host/check.c -lm -o check_fixture
./check_fixture
```

两个 case 应均为 `status=0`，最大绝对误差小于等于 0.00001。先验证拒绝未知命令、越界颜色和残缺帧。`include/pick.h` 定义接口。`include/fixture.h` 是行优先的游程编码 RGB444 测试图与参考值，`include/model_data.h` 是查表、线性层权重和统计量。`pick_begin` 接收 0 红或 1 蓝，`pick_pixel` 依次读入 160×160 个 `0x0RGB`，`pick_end` 计算三个姿态。每个颜色权重为正，异常画面也可能得到看似合理的输出。这里没有训练拒识。

## 2　仅编译 ESP-IDF 版

完整课程根目录运行。初次安装需联网并预留数 GB 工具链。`env.sh` 将 PlatformIO 工具链放在本课程的 `.local/platformio`。已经配好的本机可跳过两条 uv 安装命令。

```bash
source env.sh
uv venv --python .venv/bin/python .local/pio-env
uv pip install --python .local/pio-env/bin/python -r hardware/esp32_replay/requirements.lock
source hardware/esp32_replay/env.sh
pio run -d hardware/esp32_replay -e s3_idf -j 4
```

只有独立压缩包时，在 `esp32_replay` 目录用 Python 3.11、uv 和下列命令。压缩包不带工具链、开发板固件或模拟器。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.lock
export PLATFORMIO_CORE_DIR="$PWD/.pio-core"
.venv/bin/pio run -e s3_idf -j 4
```

这次选 [PlatformIO Espressif32 6.12.0](https://github.com/platformio/platform-espressif32/releases/tag/v6.12.0)、[ESP32‑S3‑DevKitC‑1](https://docs.platformio.org/en/latest/boards/espressif32/esp32-s3-devkitc-1.html)、ESP-IDF 5.5、8 MiB Flash，无 PSRAM 需求。主入口 `src/idf_main.c`。另留 Arduino 入口 `src/main.cpp`，只做过编译验证，在本次 QEMU 上旧 SDK 启动未通过。复现实验请显式用 `-e s3_idf`。编译和模拟均无需硬件连接。

## 3　用乐鑫 QEMU 做跨架构数值校验

[乐鑫 QEMU 说明](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/tools/qemu.html) · [二进制版本与校验值](https://github.com/espressif/esp-idf/blob/v6.1.1/tools/tools.json) · [模拟器发布](https://github.com/espressif/qemu/releases/tag/esp-develop-9.2.2-20260417)。模拟器与编译固件所用 SDK 各自锁版本。其他系统应选择对应平台文件。Ubuntu 22.04 x86_64 上需要系统或私有库中有 `libsdl2-2.0-0`、`libdecor-0-0` 和 `libslirp0` 等运行库，可用 `ldd` 检查。请在自己的环境准备相应库。下列下载仅给从头搭建的读者，在完整课程根目录使用。

```bash
mkdir -p .local/s3-emulator
curl -fLsS --retry 2 -o .local/qemu-9.2.2.tar.xz \
  https://github.com/espressif/qemu/releases/download/esp-develop-9.2.2-20260417/qemu-xtensa-softmmu-esp_develop_9.2.2_20260417-x86_64-linux-gnu.tar.xz
echo '0eecb2a34a5586c0e59110f77b9343b7b336e82fdb0e1a30e1dc1bab8a547e35  .local/qemu-9.2.2.tar.xz' | sha256sum -c - &&
  tar -xf .local/qemu-9.2.2.tar.xz -C .local/s3-emulator
```

本机完整目录只需执行这两行。`emulate.py` 临时合成一个 8 MiB 的可丢弃文件，按 0x0、0x8000、0x10000 放入三个对应的构建结果，关闭模拟网络，检查两条串行输出，超时或误差超限会失败。不会访问任何实物 Flash。

```bash
source env.sh
python hardware/esp32_replay/emulate.py --report runs/contact/my-qemu.json
```

独立包也可在包内运行 `python3 emulate.py --qemu /absolute/path/to/qemu-system-xtensa --libs /absolute/path/to/lib --report my-qemu.json`，指定本机路径。两条输出只比较模拟固件和 PyTorch 参考值。QEMU 的时间、内存访问、相机与真实板存在差别。没有实测每秒帧数、上电峰值、温升和物理抓取成功率。
