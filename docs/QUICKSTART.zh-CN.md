# 快速开始 · V1.0.1

[English](QUICKSTART.md) · [平台支持与实测状态](PLATFORMS.md) · [故障排查](TROUBLESHOOTING.md)

Alpha Research Lab 在本机运行。内置演示自行生成合成数据，并使用本地模拟券商；不需要账户、API 密钥、行情文件、模型权重或原作者的 Python 环境。安装依赖时需要联网，演示本身不下载金融数据、不发送真实订单。

## 系统要求

- Python **3.11**（实测补丁版 **3.11.18**）、Bash、现代浏览器，以及有写入权限的项目目录。
- Apple Silicon Mac，macOS **14 或更新版本**；或 glibc **2.28+** 的 64 位 Linux（x86_64/aarch64）。Windows 请使用 WSL2；当前锁定依赖不支持原生 Windows 或 Intel Mac。
- 建议预留 **4 GB 内存、3 GB 磁盘**，pip 缓存和 Docker 镜像另计；这是使用规划建议，不是测得的最低配置。不需要 GPU。
- 下载并解压源码 ZIP 即可开始，不强制要求 Git。历史研究命令可能依赖 Git、单独安装的集成工具、授权数据或历史环境，不属于本快速开始的范围。

macOS 如已使用 Homebrew，可运行 `brew install python@3.11`。Debian 12 可通过包管理器安装 `python3.11` 和 `python3.11-venv`。其他发行版先准备 Python 3.11，不要用 Python 3.12/3.13/3.14 代替。

## 安装与启动

克隆 [Alpha Research Lab](https://github.com/tristan1127/Alpha-Research-Lab) 或下载并解压源码 ZIP，在项目根目录运行以下命令。

```sh
python3.11 --version
./install.sh
./start.sh
```

浏览器访问 **http://127.0.0.1:8765**。按 Ctrl+C 停止服务。端口被占用时运行 `./start.sh --port 8766`。服务只监听本机回环地址；无需手动激活虚拟环境，项目路径可包含空格。

安装脚本在项目内创建 `.venv`，按系统和 CPU 选择固定版本、带 SHA-256 校验的依赖，最后运行 `pip check`。默认不安装 MetaTrader5、TqSdk、Tushare、TradingView 或 CUDA。需要指定解释器时使用 `ARL_PYTHON=/完整路径/python3.11 ./install.sh`，不要复用其他项目的环境。

## 合成研究演示

在控制台选择 **回测 → 运行或恢复合成演示**，或者执行：

```sh
.venv/bin/python -B -m research_platform demo --output research_runs/my-first-demo
.venv/bin/python -B -m research_platform demo --output research_runs/my-first-demo --resume
```

首次运行使用新目录。成功结果应显示 `scope: synthetic_only`、本地模拟券商、已启用的 kill switch，以及接近零的回测与重放净值差。`report.json`、`config.json` 和 `checkpoint.json` 保存报告、实际环境/源码身份和产物摘要。默认验收包含 383 次仅做多模拟成交，不能据此推断盈利能力。

控制台产物位于 Git 忽略的 `research_runs/web/v1-synthetic/`，按源码身份分开存储。命令行产物保存在你指定的目录。环境、源码、配置或文件发生变化时，恢复会明确拒绝；请保留旧结果并改用新目录。

## 开发验收

```sh
./install.sh --dev
.venv/bin/python -B -m pytest -q tests
.venv/bin/python -B tools/distribution_smoke.py
```

smoke 检查比较两份新合成演示，验证恢复，启动本地控制台，检查合成 API，再停止服务；它也会在 `research_runs/web/` 留下按源码版本登记的合成演示。测试不需要真实数据或券商。归档工具测试需要可选的 `zstd` 命令；未安装时会跳过该测试。

[可选 CPU Docker 部署](../deploy/README.md) · [方法与边界](V1_METHODOLOGY.md) · [V1.0.1 发布说明](RELEASE_V1.0.1.md)
