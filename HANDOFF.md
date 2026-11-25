# Alpha Research Lab 交接 · 2026-11-25

- 日常开发集中于主目录的 `codex/research-platform`。基线为完整 4B-2H 结果 `a90139f`，执行 `2bcd8c6`，CRSP V2 与前瞻接口 `155c78d`。模型、会计、CRSP V2、组合选择、冻结代码和 Web 入口保持原实现。
- 两个独立报告生成器迁入 `legacy/research/`。仍受冻结指纹绑定的 runner、预注册文件和依赖保留原路径。历史原件、结果位置及恢复步骤见 [研究索引](docs/RESEARCH_INDEX.md) 和 [存储规则](docs/STORAGE_POLICY.md)。
- 五个完整实验、旧 worktree 的唯一文件及临时审计记录已私有归档。SHA-256 及完整解包通过。12 个干净 worktree 已移除，分支保留，Git bundle 已恢复验证。QQQ Strategy Artifact v1 仍可在当前分支按原摘要加载。
- Python 全套离线回归 594 通过、1 项既有 xfail。两处合成测试夹具已更新为当前产物版本。回环 Web 首页、健康及实时状态均返回 200；CLI、合成切分及 CRSP 历史包和 SPY Development 摘要通过。
- SPY 2024-01-01 起继续封存，等待 WRDS 扩展下载完成。下一步按 [数据目录](docs/DATA_CATALOG.md) 验收原件、身份、日期有效映射和公司行动，再确定 [后续实验范围](docs/ROADMAP.md)。
- GitHub 待确认。现有远程 `main` 的历史含旧 TqSdk、Tushare 凭据字面量。等所有者确认轮换及远程历史处理后发起常规 PR。`codex/research-platform-clean` 为独立的本地源码快照。
