# Changelog

## Unreleased
- 收尾细节：README 数字更新（501 份真实数据集、103 个回归测试）、功能列表补异常检测/口径守卫/采样说明；验证报告补齐全部轮次；RELEASING 增加 GitHub 门面清单（About/topics/v0.2.0 tag）。
- 国内外 146 份新数据复测修复：归因对比期不再走回最初两期；单序列水平指标均值聚合；趋势表 inf 与 nan% 标题守卫；异常检测离谱偏离抑制；YR/用户数列/非金额指标误判修复。
- 归因口径修复（137 份国内外真实数据复测）：价格/比率/温度等水平类指标改均值聚合不再求和假跌；面板数据 Entity/country 入维度并同口径（共同实体）对比，覆盖集变化不再造假趋势；末期不完整周期剔除；基期接近零时不报极端百分比。
- 异常检测按原生频率（年/月/周/日），不再对年/月频面板做周度重采样；近零基线守卫。
- Schema：毫秒 epoch/month/season/名次 index 不再误选指标；close 优先于 open；净流入/净额/用电量/准备金率调整后强匹配；YYYY.M 日期解析；account balance 长指标名与 years 类指标名漏检修复；整数年份下限放宽至 1000。
- 发布时间作时间轴时增加快照谨慎提示。
- Schema 识别修复（37 份国内大厂真实数据复测）：热度 index/评分 rate/净值/人气 popularity 指标优先，序号/rank/封面尺寸/duration 不再误选；YYYYMM/YYYYMMDD 紧凑日期解析；裸 item 描述列作维度、item_id/category_id 正确识别；亚日级事件表启用小时粒度 Cohort。

## 0.2.0
- PyPI 发行名 `lubai-bizlens`（import 名与 CLI 命令仍为 `bizlens`）；GitHub Issues 模板；发布检查单 `docs/RELEASING.md`。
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
