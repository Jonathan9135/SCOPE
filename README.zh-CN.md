# SCOPE：基于最小硬件观测的 GPU Warp 调度冲突识别与消解

[English](README.md) · **简体中文** · [论文与代码对照表](CLAIMS.md) · [数据来源与许可](NOTICE.md)

处理手写数字 1 和 6 时，同一个 Warp 在两张图中都读到两个非零像素。调度器收到的启动提示也一样，但要按时完成卷积，两张图需要的加载顺序恰好相反。SCOPE 利用相邻卷积窗口的重叠区域，在数据返回时检查共享的三列中是否有非零像素，据此决定下一个加载的 Warp。

在论文研究的单加载槽模型中，六个 Warp 分别处理步幅为 2 的六个 5×5 窗口。当每次访存事务的延迟为 16 至 80 个周期时，要保证每次启动的用时不超过最优值的 102%，静态调度至少需要 4 位提示。SCOPE 用 **3 位提示和一次重叠区检测** 就能给出相同保证。十个候选检测方向中，只有 `2→1` 和 `3→4` 可行。以 `2→1` 为例，W2 的数据返回时，调度器检测它与 W1 的重叠区，判断是否要提前加载 W1。

## 快速核验

只需 **Python 3.9 或更高版本**。下载仓库后，默认核验可以离线运行，无需 GPU、第三方 Python 包或原始 MNIST 图像。

```sh
git clone https://github.com/Jonathan9135/SCOPE.git
cd SCOPE
python3 -B run.py
```

如果已下载 ZIP，解压后进入包含 `run.py` 的目录，直接执行最后一行。Windows 可用 `py -3 -B run.py`。请保留 Python 断言，避免使用 `-O` 或设置 `PYTHONOPTIMIZE`。

默认命令执行 `quick`，根据仓库中的存档记录重算结果。终端会打印本次输出目录。先看 **`REPORT.md`**，再看 **`PASS.json`** 中的 `passed` 是否为 `true`。需要核对原始精度时，可查看 `results.json` 和 `pcg/paired.csv`。各项检查的日志在 `logs/` 下。

每次运行会在 `results/` 下创建新目录。也可以用 `python3 -B run.py quick --out review` 指定一个尚不存在的目录。单独运行 `verify` 时，程序只在终端打印校验结果。

## 如何读懂结果

### 单核卷积调度

MNIST 测试集有 10,000 张图像，每张图像有 24 个卷积位点，每个位点由六个 Warp 处理。在 H3 压力访存序列下，我们用屏蔽反馈组的单核 RTL 周期总数除以 SCOPE 的周期总数，得到下表的加速比。`fixed` 表示启用重叠区检测的三位 SCOPE，`muted` 使用同一张三位表、等待相同的反馈，但总走未命中分支。

| 统计范围 | 屏蔽反馈 `muted` | SCOPE `fixed` | 加速比 |
| --- | ---: | ---: | ---: |
| 实测提速的 20,106 个位点（8.38%） | 273,175,065 | 239,440,639 | **1.1409×** |
| 全部 240,000 个位点 | 3,547,310,908 | 3,513,576,482 | **1.0096×** |

其余 219,894 个位点用时相同。与四位静态调度（`static`）相比，SCOPE 在全部位点逐一持平，少用一位启动提示。上表只计算卷积网格的正序运行周期。逆序回放用于检查结果是否一致，主机上的分类步骤单独核验。

- **分类正确性**　100,000 个类别分数与参照 CNN 逐位一致，10,000 张图像中有 9,630 张分类正确。SCOPE 保持了原网络 96.30% 的准确率。
- **反馈时机**　在 MnasNet 的双加载槽、无缓存配置下，等待反馈会让一个槽闲置。原方案在 57,600 次启动中有 52,868 次超时。另取同一位置的 128 组输入，把 W2 调到第二位后，超时从 76 次降到 0 次。修改后的方案只在这 128 组上复测过。
- **硬件开销**　在 SKY130 HD 下，三位控制器本身比四位静态控制器大 14.91%。加上 24 项提示队列后，按位紧凑存储可使总面积减少 11.09%，每条提示占一个字节时总面积则增加 2.70%。

### CNN 推理与 OpenROAD 布局

以下实验各有自己的基线和计时范围，加速比不能相乘。

| 实验 | 比较方式 | 结果 |
| --- | --- | ---: |
| CNN 模拟器 | 固定批量和写回内容，串行执行与计算访存重叠相比 | 1.437× |
| CNN 模拟器历史版本 | 早期分块内核与批处理内核相比，写回内容和模拟器版本均有变化 | 23.83× |
| 16 个 NSM 的整网 RTL | 串行阻塞加载与异步重叠执行相比，处理 10,000 张图像 | 1.134× |
| 离线 PCG 求解 | 原 CUDA 实现与 CUDA Graph 回放加算子融合相比，取十组配对加速比的中位数 | 1.959× |
| 完整布局 | 外部 CPU、CUDA 不启用图回放、CUDA 启用图回放，单个随机种子 | 9.97、12.49、12.90 秒 |

## 从论文找到实现

| 论文位置 | 代码与核验入口 |
| --- | --- |
| 第 2 节 · CNN 推理 | [训练与推理](cnn/cuda/README.md)、[串行与重叠内核](cnn/kernels/)、[NutShellGPU 实现说明](nutshellgpu/README.md) |
| 第 3–5 节 · 提示位宽与检测方向 | [有限枚举](analysis/fixed.py)、[时间界](analysis/timing.tex)、[调度表](rtl/trial01/setup/programs.json) |
| 第 6 节 · MNIST 与跨数据集对照 | [单核 RTL](rtl/reproduction/rtl/)、[逐位点核验](analysis/check_application.py)、[训练集拟合与面积比较](analysis/check_r11.py) |
| 第 7 节 · 缓存与双加载槽 | [MnasNet 实验](transfer/)、[时序记录提取](analysis/extract_slots.py) |
| 第 8 节 · 面积与时序 | [控制器与综合记录](controller/) |
| 第 9 节 · OpenROAD | [布局实验说明](openroad/README.md)、[离线 PCG](solvers/pcg/)、[布局求解器](solvers/e8/) |

完整的图表索引、补充实验和外部工具要求见 [CLAIMS.md](CLAIMS.md)。

## 选择运行模式

在仓库根目录运行 `python3 -B run.py --help` 查看全部选项。下表第一列的模式名接在 `python3 -B run.py` 后面，例如 `python3 -B run.py plots`。

### 仅使用公开仓库或自行准备的 MNIST 文件

| 模式 | 执行内容 | 额外依赖 |
| --- | --- | --- |
| `verify` | 按 [SHA256SUMS](SHA256SUMS) 校验文件完整性 | 无 |
| `quick`（默认） | 核验有限枚举、时间界、H3 记录、跨工作负载结果、控制器面积和求解器数据 | 无 |
| `plots` | 重新生成论文的十张英文矢量图并比较 PDF 哈希 | ReportLab |
| `cnn` | 编译 C++ 参照实现和模拟器，在 10,000 张图像上运行五种配置 | MNIST 测试集、NumPy、C++17 |
| `rtl` | 重建三种 H3 单核设计，对图像 0–3 和 9996–9999 做正逆序回放 | MNIST 测试集、NumPy、Verilator 工具链 |
| `grid` | 检查异步访存单元，与原阻塞式核心逐周期比对 | Verilator 工具链、POSIX shell |
| `solvers` | 在 CPU 上检查 3×3 方程组和 128 个单元的合成布局 | NumPy、C++17 |
| `openroad` | 用模拟数据库验证 Tcl 导出、导入和核验流程 | NumPy、C++17、Tcl 8.5 或 8.6、POSIX shell |

`solvers` 和 `openroad` 只检查实现和接口，不测量 GPU 性能。`grid` 也不会重跑 16 个 NSM 的整网计时。

### 需要独立数据包的模式

下列命令需要 **`SCOPE-r11-Data.zip`**。该数据包未随 Git 仓库发布。若已持有，可放在仓库目录的上一级，或运行 `python3 -B run.py full --data /path/to/SCOPE-r11-Data.zip`。数据包校验信息见 [studies.json](studies.json)。

| 模式 | 执行内容 | 除数据包外的依赖 |
| --- | --- | --- |
| `full` | 先执行 `quick`，再核验 `mnist`、`transfer` 和 `theory` 三组存档 | NumPy |
| `mnist` | 从 2,500 个四图块重建 H3 表格，检查逆序记录、分类分数和整网输出字节 | NumPy |
| `transfer` | 核验 MnasNet 输入张量、原始报告、主对照和双槽样本 | 无 |
| `rebuild-transfer` | 从存档运行记录重建 30 个记录文件和 45 个分析文件 | NumPy、pandas |
| `slots` | 重建双槽 RTL，运行定向测试、负对照和 12,288 条位点轨迹 | NumPy、pandas、Verilator 工具链 |
| `theory` | 运行 62 项补充检查，核对编码表和代价表 | NumPy |
| `extract` | 解压三项原始研究，各自保留独立的说明文件 | 无 |

`full` 复核已有记录。若要重新运行仿真，请选择 `cnn`、`rtl`、`grid` 或 `slots`。解压并核验一次完整数据包约需 2 GB 可用空间。内存有限时可加 `--serial`。

## 可选环境与输入

默认核验不需要以下安装步骤。其他模式推荐使用 Python 3.12 和独立虚拟环境。以下示例适用于 macOS 或 Linux。Windows 用户可在 WSL 中编译原生代码。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B run.py plots
```

安装依赖时，pip 默认访问软件包索引。运行脚本不会自动安装依赖。图 1 和图 4 在可用时使用 Arial，否则使用 Bitstream Vera。若字体或 ReportLab 版本有差异，请查看输出中的 `figures.json`。使用 `--strict-plots` 可要求十张 PDF 的哈希全部匹配。

### 准备 MNIST 测试集

`cnn` 和 `rtl` 需要原始测试图像 `t10k-images-idx3-ubyte` 和标签 `t10k-labels-idx1-ubyte`，支持未压缩文件及对应的 `.gz` 文件。使用 TorchVision 时，两者通常位于 `MNIST/raw/`。将下方路径换成你自己的目录，脚本会先核对解压后的 SHA-256。

```sh
python -B prepare_mnist.py /path/to/MNIST/raw
python -B run.py cnn --cxx clang++
```

### 运行 RTL 仿真

参考环境使用 Verilator 5.054、make 和支持 C++20 的编译器。`rtl` 需先准备 MNIST，`grid` 可独立执行。

```sh
python -B run.py rtl -j 3
python -B run.py grid -j 3
```

如需指定 Verilator 路径，可加 `--verilator /opt/verilator/bin/verilator --root /opt/verilator/share/verilator`。后一个目录应包含 `include/verilated.h`。默认在 `/tmp` 下构建，也可通过 `--scratch` 指定已存在、仅含 ASCII 字符且无空格的路径。

## 出错时先看什么

- **提示文件缺失或被修改**　先运行 `python3 -B run.py verify`，按提示检查相应文件。使用同一提交中的源码和校验清单，避免混用版本。
- **有报告却没有 `PASS.json`**　报告可能在其他检查结束前就已生成。检查终端最后一行及 `logs/` 中对应的日志。负对照会故意提供错误输入，由外层检查确认程序正确拒绝了它。
- **缺少原始数据**　先用 `quick` 核对公开记录。原始 IDX、完整研究档案、原始 CAD 数据库和论文稿件均不在本仓库中。

软件、数据及第三方代码遵循各自的许可与署名要求，详见 [NOTICE.md](NOTICE.md)。
