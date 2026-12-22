# 发布检查单（PyPI）

发行名：`lubai-bizlens`（import 名与 CLI 命令均为 `bizlens`）。

## 一次性准备
1. 注册 PyPI 账号：https://pypi.org/account/register/
2. 开启两步验证（PyPI 强制要求）。
3. 生成 API token：PyPI → Account settings → API tokens → Add API token。
   首次发布前 scope 选 "Entire account"，发布后改为只限 `lubai-bizlens` 项目。
   Token 只显示一次，存入密码管理器，不要写进代码或聊天记录。

## 每次发布
1. 更新 `pyproject.toml` 的 `version` 与 `CHANGELOG.md`，提交推送，CI 全绿。
2. 构建：
   ```bash
   python -m pip install --upgrade build twine
   python -m build
   twine check dist/*
   ```
3. 先传 TestPyPI 验证（可选但推荐）：
   ```bash
   twine upload --repository testpypi dist/*
   pip install --index-url https://test.pypi.org/simple/ lubai-bizlens
   ```
4. 正式上传：
   ```bash
   twine upload dist/*
   ```
   用户名填 `__token__`，密码填 API token（含 `pypi-` 前缀）。
5. 发布后验证（干净环境）：
   ```bash
   pip install lubai-bizlens
   bizlens version
   bizlens demo --output ./demo_reports
   ```
6. 在 GitHub 打 tag 并建 Release，附 CHANGELOG 对应段落。
