# Troubleshooting / 故障排查

| Symptom / 现象 | Action / 处理 |
| --- | --- |
| Python not found or wrong version / Python 缺失或版本错误 | Install Python 3.11 with venv support. Set `ARL_PYTHON` to that executable if needed. 安装 Python 3.11，可通过 `ARL_PYTHON` 指定解释器。 |
| Unsupported architecture / 架构不支持 | Check `docs/PLATFORMS.md`. Native Windows and Intel macOS are not supported by this release. Windows 使用 WSL2。 |
| Dependency download fails / 依赖下载失败 | Check access to `pypi.org`, `files.pythonhosted.org`, and on Linux `download-r2.pytorch.org`. Retry `./install.sh`; do not disable TLS or hash checks. 检查网络后重试，不要关闭 TLS 或摘要校验。 |
| No matching wheel / 找不到匹配 wheel | Use Python 3.11, a supported CPU/OS, macOS 14+ or glibc 2.28+. Source builds are deliberately disabled. 核对平台和版本；本安装流程不隐式源码编译。 |
| Existing environment has conflicts / 已有环境冲突 | Preserve/rename `.venv`, then run the installer to create a fresh environment. Never remove research output to fix package conflicts. 保留并改名旧 `.venv` 后重建，不删除研究产物。 |
| Port 8765 occupied / 端口占用 | `./start.sh --port 8766`; visit the matching localhost URL. |
| Resume refuses the run / 无法恢复 | Runtime/source/configuration/artifact hashes changed. Preserve the old directory and use a new output path; do not edit its receipt. 保留旧目录，改用新目录，不修改冻结收据。 |
| Data/provider panels empty / 数据或供应商入口不可用 | Expected on a clean install. Use the synthetic demo. Optional integrations require separate installation, credentials and data rights. 干净安装没有行情和账户，这是预期行为。 |
| File picker unavailable / 文件选择器不可用 | Linux needs tkinter and a graphical session. Docker is headless; the synthetic demo does not need a picker. |
| Docker browser connection fails / Docker 无法访问 | Use the supplied Compose file and `http://127.0.0.1:8765`; inspect `docker compose -f deploy/compose.yaml logs lab`. Do not broaden the host binding. |
| Old research protocol rejects this environment / 历史协议拒绝新环境 | Restore its original source/environment using the research index. Distribution packaging is not permission to change frozen hashes or re-evaluate sealed data. 恢复历史源码和环境，不能绕过摘要或封存规则。 |

Diagnostics: `.venv/bin/python -m pip check`, `.venv/bin/python --version`, and the local `logs/` directory. Do not post account settings, credentials, market rows or full private research artifacts in public issues. Report the command, OS/CPU, package versions and a sanitized error instead.
