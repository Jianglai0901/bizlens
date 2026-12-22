# Changelog

## Unreleased
- 分析深度：时间序列异常检测（滚动中位数+MAD，大盘与分群序列，异常表+洞察）；漏斗阶段词典可配置（引擎参数/CLI --funnel-stages）；RFM 分层阈值透明化（阈值说明表）。
- UI 拆分：app.py（1,633 行）按职责拆为 common/sidebar/workbench/results/export/skill_studio，app.py 瘦身为入口编排，行为不变（元素清单对比一致）。
- 大表采样：超过 20 万行自动随机采样（固定种子可复现），manifest 记录口径，报告首条洞察明示样本口径；CLI `--max-rows` 可调，0 为全量。
- UI 冒烟测试：Streamlit AppTest 覆盖启动、演示数据加载、下钻与导出区。
- 定位收窄：临床/医院 Skill 移至 `skills/examples/`；README 增加在线演示、CI 徽章与验证证据。
- 验证报告入库 `docs/VALIDATION.md`（181 份真实公开数据集）。
- CI 增加 pandas 2.x/3.x 矩阵。

## 0.1.0
- 一键分析引擎：质量审计、异动归因、电商 RFM/帕累托、Cohort、漏斗、A/B 检验、驱动因子。
- 内置演示数据、run manifest、字段映射复用、下钻过滤、fg-data-profiling 基准对比。
- 四轮硬化：4,000+ 模糊用例、520 份真值校验、181 份真实数据集，62 个回归测试。
