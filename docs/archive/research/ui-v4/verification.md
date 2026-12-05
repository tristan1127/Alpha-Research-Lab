> Historical narrative, retained for context. This publication copy normalizes local paths and links; the immutable original lives in the private research history. See [research index](../../../RESEARCH_INDEX.md).

# V4 Liquid Glass 验收报告

本分支以 `37df57a` 为基线。生产界面使用现有 FastAPI 路由和本地产物。总览显示训练进度、已保存策略数、验证分数和所选数据文件，未获得的数据会显示空态。验证分数使用后端原有字段，与因子 IC 和独立样本外评估分开呈现。

## 运行与复验

在已安装项目依赖的 Python 环境中运行 `python run_web.py`，打开 `http://127.0.0.1:8765`。界面及 Chart.js 4.4.1 从同一服务加载。Chart.js 和随包分发的 @kurkle/color 的 MIT 许可位于 vendor 目录 (retained privately; see [research index](../../../RESEARCH_INDEX.md))。

浏览器检查使用 web-ui.cjs (retained privately; see [research index](../../../RESEARCH_INDEX.md))。每个页面请求均由 Playwright 拦截，测试中的训练、回测、行情、AI 和通知响应也来自内存 fixture。可在临时目录安装 Playwright Core 后运行：

```sh
npm install --prefix /tmp/arl-ui-test playwright-core@1.58.2
NODE_PATH=/tmp/arl-ui-test/node_modules ARL_UI_SCREENSHOTS=/tmp/arl-ui-shots \
  node tests/browser/web-ui.cjs

PLAYWRIGHT_BROWSERS_PATH=/tmp/arl-ui-browsers \
  /tmp/arl-ui-test/node_modules/.bin/playwright-core install webkit
NODE_PATH=/tmp/arl-ui-test/node_modules PLAYWRIGHT_BROWSERS_PATH=/tmp/arl-ui-browsers \
  ARL_UI_ENGINE=webkit node tests/browser/web-ui.cjs
```

## 测试结果

| 检查 | 结果 |
| --- | --- |
| Chrome 157.0.8103.79 和 Playwright WebKit 26.0 | 两个引擎通过六个页面、1440 / 1024 / 768 / 390 px、双语主题设置、键盘操作、模拟交互和网络错误空态。Chrome 另通过系统降低透明度模拟。 |
| 本地 FastAPI 启动 | 在隔离 Git 副本中运行真实 `run_web.py`。Chrome 通过回环连接读取脱敏配置、空总览和空回测报告，切换语言与页面。 |
| 聚焦 Python 回归 | 14 通过。包括原生文件选择器、回环 launcher、实时监控恢复停驻、配置脱敏、回测报告和双语资源契约。 |
| Git 隔离副本中的 Python 安全回归 | `main` 基线 327 通过、19 失败、4 排除。UI 分支 329 通过、19 失败、4 排除。19 个失败的测试 ID 一致。 |
| 静态检查 | JavaScript 语法、HTML ID 和 i18n key 引用、`git diff --check`、根许可证和受保护路径检查通过。 |

Python 回归使用显式目录并排除运行训练或进入留出集阶梯的四项测试。对照测试都使用 Git 隔离副本，避免旧设置恢复测试影响工作目录。

```sh
python -m pytest -q tests/unit tests/property tests/smoke \
  -k 'not small_offline_cli_end_to_end and not web_worker_two_step_training_is_offline_and_isolated and not holdout_rejected_before_features_or_gradient and not ordinary_backtest_cannot_expose_unsealed_holdout'
```

Safari 使用 WebKit 引擎验收。当前环境没有独立的 Edge 应用，Chromium 行为由 Chrome 验证。截图为实际实现的浏览器渲染，接口处于无研究记录的测试环境。

## 功能回归对照

| 模块 | 实际界面与 API | 交互验收 |
| --- | --- | --- |
| 总览 | 读取 `/api/config?redact=true`、`/api/overview`、`/api/strategies`、`/api/training/status`、`/api/backtest/report`、`/api/backtest/equity`。 | 空数据与服务错误应区分；有历史日期轴时支持 3 个月、1 年和全部。 |
| 实验 | 读取 `/api/symbols/{symbol}`、当前任务与选定标的进度。显式开始、重训、停止、导入使用 `/api/training/{start,stop,import}`。策略和训练导出通过各自 `/{symbol}/export` 下载。 | 搜索、状态筛选、详情和输入在切换语言时保留。训练、导入、导出、日志与 SSE 分析在模拟 API 下验收。 |
| 因子实验室 | 使用 `/api/strategies` 的本地策略目录，展示公式、品种、周期、搜索分数和策略文件。 | 公式按原始数据渲染。包含 HTML 字符的测试公式不会插入 HTML 元素。 |
| 回测 | 读取状态、报告、曲线与保存的 PNG。显式调用策略选择、最优策略同步、启动和停止。费用输入仍以单边百分比传给 API。 | 原报告绩效与费用独立于待运行设置。净值与滚动夏普使用报告数据；抽样回撤与报告最大回撤分别标注。进入页面不会同步策略或启动回测。 |
| 数据集 | `POST /api/data-file/browse` 调用现有原生文件选择流程。数据文件元数据复用 `config` 与 `overview`。 | 模拟取消和成功回调均通过。macOS 文件选择器的 `/usr/bin/osascript` 实现沿用原文件并通过聚焦测试。 |
| 审计与追溯 | 展示接口返回的产物、数据、策略和日志路径；日志通过 `/api/debug/logs` 读取，调试设定通过 `PUT /api/settings?redact=true` 保存。实时监控从这里进入。 | 审计日志、调试开关、已保存监控项暂停状态、显式恢复 / 暂停 / 添加 / 移除，以及飞书保存、测试与清除均通过模拟验证。 |

其他显式入口包括 `/api/ai/providers` 本地通道检查、`POST /api/ai/analyze-training`、TradingView 连通性测试、以及飞书配置和发送测试。启动 FastAPI 时恢复监控配置，调度线程等到用户添加或恢复监控才启动。页面启动检查观察到的浏览器请求均为同源读取，测试也确认浏览回测页和实时监控页不会触发写请求。旧版文件选择与最优策略同步的 GET 路由依然兼容，新界面使用 POST。旧服务路径保留原响应，控制台读取或提交配置时使用脱敏响应。

现有 Web API 能提供当前训练任务、所选标的进度、本地已保存策略及最新回测产物。完整的实验注册表、因子候选库、数据集清单和质量分、完整研究账本与修订时间线在界面中标明范围。最终留出集只显示封存规则。此次验收使用模拟数据和空白隔离 API，未发起真实训练、回测、交易、行情下载、账户连接或最终评估。

## 截图

- 浅色 · 简体中文 (retained privately; see [research index](../../../RESEARCH_INDEX.md))
- 浅色 · English (retained privately; see [research index](../../../RESEARCH_INDEX.md))
- 深色 · English (retained privately; see [research index](../../../RESEARCH_INDEX.md))
- 390 px 手机 · 实验 · 简体中文 (retained privately; see [research index](../../../RESEARCH_INDEX.md))

材质与布局对照用户提供的 V4 原型，参考 MARGIN 的发丝描边、内高光与层叠投影。小型控件和面板统一使用原生 CSS 磨砂玻璃，并为不支持模糊和降低透明度的场景提供实色。 [MARGIN 材质参考](https://github.com/jiuyang5354/bilibili-margin/blob/main/src/content/styles/12-materials.css)
