# 🔭 BizLens — 面向业务场景的一键商业智能数据分析引擎

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-2563EB?logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/Streamlit-Interactive_Workbench-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/CLI-Typer_%2B_Rich-10B981" alt="CLI"/>
  <img src="https://img.shields.io/badge/License-MIT-F59E0B" alt="MIT License"/>
  <a href="https://github.com/Jianglai0901/bizlens/actions/workflows/ci.yml"><img src="https://github.com/Jianglai0901/bizlens/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
</p>

<p align="center">
  <b>🚀 <a href="https://bizlens-3h9uu3fckj4dnf9ftvxm9z.streamlit.app/">在线演示（免登录）</a></b>
  · 已用 <b>501 份真实公开数据集</b>验证（见 <a href="docs/VALIDATION.md">验证报告</a>）
  · 103 个回归测试
</p>

**BizLens** 是一款专为**业务数据分析师（Business / Product Data Analyst）**打造的一键式商业数据分析开源软件。

不同于只输出“均值、方差、皮尔逊相关系数”的传统统计型 `AutoEDA` 工具，也不同于口径容易产生幻觉的纯大模型对话工具，**BizLens** 将一线互联网大厂与零售行业最核心的**确定性业务分析模型**自动化串联：只需上传一张 `CSV / Excel / Parquet` 数据表（或一键加载内置行业数据），即可自动识别字段角色、点亮匹配的业务分析框架，并一键导出**离线交互式 HTML 报告、Word/Markdown 商业复盘文档，以及可直接导入 CRM 落地的业务人群包 CSV**。

---

## 🖼️ 演示预览

![BizLens 演示数据分析结果](docs/images/demo-dashboard.png)

内置演示数据（6,909 笔电商订单）一键分析：月度 GMV 归因、渠道笔单价、商品帕累托、区域占比。本地启动后点侧边栏「一键加载内置电商演示数据」即可复现。

## 🚀 在线演示

**在线演示（免登录）**：https://bizlens-3h9uu3fckj4dnf9ftvxm9z.streamlit.app/ —— 打开后点侧边栏「一键加载内置电商演示数据」即可体验完整分析流程。

## ✨ 为什么选择 BizLens？（与主流开源方案对比）

| 工具类型 | 代表项目 | 优势 | 局限性 | **BizLens 的解决方案** |
| :--- | :--- | :--- | :--- | :--- |
| **统计探查型 AutoEDA** | `ydata-profiling`, `Sweetviz` | 字段缺失率、分布统计极全 | 只有统计学语言，回答不了“大盘为何下跌”“该召回谁” | 内置 **异动归因、RFM、漏斗、Cohort、帕累托、A/B 检验** 业务语言 |
| **交互拖拽画图工具** | `PyGWalker`, `Dtale` | 类 Tableau 自由拖拽画图 | 只是绘图器，仍需人工逐维探索，无法一键产出复盘结论 | **规则洞察引擎**自动输出 `[核心表现 + 归因诊断 + 落地动作]` |
| **AI 自然语言分析** | `PandasAI`, `LIDA` | 对话式写代码出图 | 易出现**算数幻觉与口径漂移**（商业汇报大忌） | **确定性统计引擎算数 + 可选大模型仅基于精准 JSON 润色策略** |
| **传统行业看板脚本** | 各类硬编码 Demo | 贴近单一数据集 | 列名一换就报错，无法通用复用 | **Smart Schema Mapper** 智能识别中英文字段语义，支持任意表接入 |

---

## 🧩 核心架构与能力矩阵

```mermaid
flowchart LR
    R["原始杂乱数据源 (.zip / UCI .data + .names / 多分表)"] --> RF["🛠️ Smart Data Refinery (一键过滤杂项/补表头/合并标准表)"]
    RF --> A["标准数据源接入 (CSV / Excel / Parquet)"]
    A --> B["Smart Schema Mapper (智能语义映射)"]
    B --> C["Auto-Routing 分析路由引擎"]
    C --> D1["🩺 数据质量健康评分 & 3×IQR 离群检测"]
    C --> D2["📉 时间趋势监控 & 多维异动贡献度瀑布图"]
    C --> D3["🛍️ 电商套件: GMV公式拆解 / RFM八大分层 / 帕累托ABC"]
    C --> D4["📱 增长套件: Cohort同期群留存 / 漏斗瓶颈下钻 / A-B实验检验"]
    C --> D5["📊 通用截面套件: ANOVA/Kruskal分群显著性 & 关键驱动因子"]
    D1 & D2 & D3 & D4 & D5 --> E["确定性规则洞察引擎 (100% 离线精准口径)"]
    E --> F["可选: OpenAI / DeepSeek 兼容大模型高管策略报告"]
    E & F --> G["📦 一键交付物导出 (离线交互HTML / Word .docx / Markdown / 人群包CSV)"]
```

### 自动点亮的分析引擎

1. **🩺 数据质量健康体检（任意表自动触发）**
   - 0–100 数据健康度量化评分、字段级缺失率/重复行/零值/负值审计、$3 \times \text{IQR}$ 极端异常值定位及皮尔逊相关性热力图，自动导出异常记录明细表。
2. **📉 时间序列监控与指标异动多维归因（含 `时间 + 数值指标` 自动触发）**
   - 自动识别日/周/月最佳聚合粒度并规避末尾残缺周期误判；对环比波动自动跨维度（地区/渠道/品类）计算**异动贡献率（$\Delta M_i / \Delta M_{\text{total}}$）**并绘制异动拆解瀑布图。
   - **口径守卫**：价格/比率/温度等水平类指标按均值聚合（不求和造假跌）；跨国面板数据同口径（共同实体）对比；基期接近零时不报极端百分比。
   - **异常检测**：滚动中位数 + MAD 稳健 Z，按原生频率对大盘与分群序列双层检测，输出异常表与洞察（标注统计信号≠因果）。
3. **🛍️ 电商零售核心模型（含 `用户ID + 时间 + 金额` / `商品列` 自动触发）**
   - **GMV 黄金公式拆解**：拆解 $\text{GMV} = \text{成交用户数} \times \text{购买频次} \times \text{平均笔单价 (AOV)}$；
   - **RFM 八大用户价值分层**（附分层阈值说明表，口径透明可审计）：对比各层用户占比 vs 营收贡献占比，并**自动提取《高价值流失预警客户名单 CSV》（重要保持 + 重要挽留客户）**赋能私域召回；
   - **帕累托（80/20 二八法则）ABC 分级**：精准定位贡献前 80% 营收的 A 类核心爆品与 C 类长尾滞销品。
4. **🔄 Cohort 同期群留存热力图（含 `用户ID + 时间` 自动触发）**
   - 按首购/首访周期构建日/周/月同期群留存率矩阵热力图，量化新客二次激活拐点。
5. **🔻 全链路转化漏斗与流失瓶颈多维下钻（含 `用户ID + 行为事件列` 自动触发）**
   - 智能还原漏斗阶段顺序（阶段词典可配置：引擎参数 / CLI `--funnel-stages` 自定义行业词表），锁定全链路**最大流失率环节**，并自动跨客户端/渠道下钻找出拖累该瓶颈的垫底细分群体。
6. **🧪 工业级 A/B 实验统计检验工作台（含 `分组列 + 转化/连续指标` 自动触发）**
   - 内置大厂必查的 **SRM（Sample Ratio Mismatch）卡方分流比例校验**；
   - 转化率指标采用**双比例 $Z$ 检验**，连续型重尾指标（如人均营收 ARPU）同时输出 **Welch's $t$ 检验 + Mann-Whitney $U$ 非参数检验**、95% 置信区间及统计功效（Power），直接给出是否推全上线的严谨决策。

---

## 🚀 30 秒快速开始

### 方式一：使用 `uv`（推荐，极速零配置）

```bash
# 1. 克隆仓库并安装依赖
git clone https://github.com/Jianglai0901/bizlens.git
cd bizlens
uv sync --extra dev

# 2. 零准备演示：内置电商订单数据（可复现，含直播渠道异动故事）跑完整分析
uv run bizlens demo --output ./demo_reports

# 3. 一键启动交互式 Streamlit Web 工作台（侧边栏可一键加载内置演示数据）
uv run bizlens ui

# 4. 【中间规整工具】把 UCI 下载的杂乱 .zip 或含 .data / .names 的文件夹一键整理为干净 CSV
uv run bizlens refine ./heart+disease.zip --output ./heart_disease_cleaned.csv

# 5. 分析任意本地 CSV / Excel / Parquet 或直接分析原始压缩包/文件夹
uv run bizlens analyze ./your_orders.csv --output ./my_reports

# 6. 字段映射可保存复用（最小语义层）：确认一次口径，之后跳过自动识别
uv run bizlens analyze ./your_orders.csv --save-mapping ./mapping.json
uv run bizlens analyze ./your_orders.csv --mapping ./mapping.json
```

> 每次分析都会在输出目录生成 `*_run_manifest.json` 运行清单，记录数据内容哈希、字段映射、激活模块与版本号，结论可复现、可审计。超过 20 万行自动随机采样（固定种子，报告首条洞察明示样本口径；CLI `--max-rows 0` 可全量）。

### 方式二：使用标准 `pip`

```bash
pip install lubai-bizlens
bizlens demo --output ./demo_reports
bizlens ui
```

从源码开发安装：

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e ".[dev]"
bizlens ui
```

---

## 📦 一键导出的四大交付物示例

运行 `bizlens analyze` 或在 Web 界面点击 **“一键下载全套交付包 (.zip)”** 后，将自动生成：

```text
demo_output/ecommerce_orders/
├── ecommerce_orders_interactive_report.html     # 单文件离线交互式 HTML 报告（内嵌 Plotly，发给业务方双击即看）
├── ecommerce_orders_business_review.docx        # 排版完整的 Microsoft Word 商业分析复盘报告
├── ecommerce_orders_business_review.md          # Markdown 商业复盘文档（适合粘贴至飞书/语雀/Notion）
└── actionable_lists/                            # UTF-8-SIG 防乱码业务落地 CSV 包（Excel 直接打开）
    ├── rfm_high_value_churn_risk_users.csv      # 可直接导入 CRM 发券召回的高价值沉睡客户清单
    ├── pareto_abc_classification.csv            # 商品 ABC 价值分级与累计营收贡献表
    └── quality_outlier_records.csv              # 超 3 倍 IQR 极端异常订单待核查清单
```

---

## 🐍 作为 Python SDK 在 Notebook / 脚本中调用

```python
from bizlens.core.loader import load_dataset
from bizlens.engine import run_one_click_analysis
from bizlens.exporters.html_exporter import save_html_report

df, name = load_dataset("orders.csv")
report = run_one_click_analysis(df, dataset_name=name)

# 查看所有自动提炼的业务洞察
for insight in report.all_insights:
    print(f"[{insight.module}] {insight.title} -> {insight.action}")

# 导出单文件离线交互式 HTML 报告
save_html_report(report, "orders_report.html", offline_bundle=True)
```

---

## 📚 数据分析师面试指南

如果你正在准备**数据分析师 / 商业分析师 / 产品增长分析师**面试，请务必阅读仓库内置的专项文档：
👉 **[docs/BENCHMARK.md](docs/BENCHMARK.md)**（与 fg-data-profiling 同数据集基准对比，含诚实结论）

👉 **[docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)**（内含简历 STAR 项目写法模板、各业务模型口径公式详解及 6 大高频深水区追问满分回答）。

---

## 🧪 运行单元测试

```bash
uv run pytest -v
```

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源，欢迎提交 Issue 与 Pull Request 扩展更多垂直行业分析模板（如广告投放归因、库存周转预警、SaaS 订阅流失预测等）。


## 🧩 Skill 示例

内置 Skill 聚焦电商增长与产品 A/B；`skills/examples/` 下有临床/医院场景的示例 Skill，演示如何把同一引擎迁移到其他行业。
