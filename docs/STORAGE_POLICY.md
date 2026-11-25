# 实验存储与归档

| 位置 | 内容 |
| --- | --- |
| `~/Quant-Lab/Alpha-Research-Lab/` | 源码、配置、测试、UI、文档与实验入口。 |
| `~/QuantData/CRSP/` | 原始授权数据、核验数据集与取数证据。 |
| `~/QuantData/Alpha-Research-Lab/runs/` | 当前活动实验。每次正式实验使用新的目录。 |
| `~/QuantData/Alpha-Research-Lab/results/` | 已完成实验的报告、统计、冻结配置与常用图表或策略。 |
| `~/QuantData/Alpha-Research-Lab/archive/` | 私有无损归档与可恢复 Git bundle。 |

每个正式实验保留一份权威报告、冻结配置、机器可读统计，以及复现所需的图表、checkpoint、策略、候选、日志和审计收据。登记代码提交、数据摘要、时间边界、随机种子和成本。旧路径可能是精简结果的链接。需要完整运行树时，解包到新目录。

归档使用已安装的 `zstd` 与支持 tar 解包过滤器的 Python，例如 3.11.18。确认实验已结束后，从仓库根目录执行：

```sh
lab_python="$HOME/Quant-Lab/AlphaMaster/.venv/bin/python"
lab_storage="$HOME/QuantData/Alpha-Research-Lab"
run_id=phase4b2h-20261125-v1
restore_dir="$(mktemp -d)"
"$lab_python" tools/research_archive.py restore \
  "$lab_storage/archive/$run_id" "$restore_dir/$run_id"
```

下一次归档时，用 `tools/research_archive.py pack SOURCE PACKAGE` 打包已完成的独立运行目录，再用 `restore` 验证。每个包内的 `manifest.json` 记录压缩文件和每份原件的 SHA-256 及空目录。删除工作副本前，对照原目录、归档解包结果及已安装包的摘要。私有归档包含受限数据和 checkpoint，仅按授权保留和备份。缓存可直接清理。用途未明的文件先归档。下载中的 WRDS 文件及密封分区保持原位。

Web 仍使用仓库内 Git 忽略的 `research_runs/web/`。旧 2G 和 2H 路径及 CRSP 的 Tier B、2E、2F 报告路径保留本地链接。停止常驻 worktree 前校验分支引用、Git bundle 和独有的忽略文件。 [归档索引与代码恢复](RESEARCH_INDEX.md)
