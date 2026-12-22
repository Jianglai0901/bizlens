# BizLens 真实数据压力测试报告

_2026-12-22 · 数据：Superstore（10,800 行）、Telco 客户流失（7,043 行）、Titanic（891 行）+ 9 类边界构造数据_

## 测出的问题（已修复）

1. **带空格/驼峰列名识别失败**：Superstore 的 `Customer ID`、`Order ID`、`Product Name` 全部没识别出来，RFM/Cohort/帕累托整个没跑——真实业务表最常见的列名格式。修复：列名规范化（空格/连字符/驼峰转下划线）后再匹配。修复后 Superstore 五大模块全开。
2. **指标选错**：Telco 流失数据把 `tenure`（在网时长）当核心指标，`MonthlyCharges` 没识别；Titanic 把 `Age` 当指标。修复：指标词表加入 charges/fare，配合驼峰拆分，Telco 正确识别 MonthlyCharges，Titanic 识别 Fare。
3. **转化列漏检**：`Churn`、`Survived` 没被识别为二元转化列。修复：词表加入 churn/survived。
4. **日/月日期被交换**：`03/11/2026`（11月3日）被解析成 3月11日，归因凭空造出 -85.6% 的假崩盘——最危险的一类错误。修复：从数据本身检测 day-first（首段>12）再解析，修复后归因恢复真实值 -3.30%。
5. **小样本胡说**：10 行数据跑 RFM 输出“核心客群 0.0% 人数贡献 0.0% 营收”。修复：有效订单 <30 行不跑电商模块。
6. **全缺失指标造趋势**：指标全 NaN 时归因输出“0 → 0，变动 +0.00%”。修复：指标全零/全缺失不跑归因。
7. **p=0 写法**：p 值不可能为 0。修复：统一显示 p<0.001。

## 测出但未修（下一步）

- **退款单被静默忽略**：负金额订单被过滤且报告不提，退款率高的业务会高估营收。应在质量体检或电商模块单列退款笔数/金额。
- **宽表噪声驱动因子**：53 个随机特征时，ρ=-0.03 的噪声列被报为“关联最强”，缺少显著性/效应量门槛提示。
- **Superstore 缺失率 6.76%、重复率 4.67%** 口径待核对（疑似 Postal Code 缺失与整行重复判定过严）。
- **Telco 的 TotalCharges 是带空格字符串**，未做数值化尝试，指标候选池漏掉它。

## 表现好的方面

- 中文列名全识别，五大模块正确路由。
- 48 万行大表 5 秒跑完；20% 缺失+重复注入下结论稳定。
- 纯文本表、常数指标不崩溃、不胡编。

修复后 30 个单元测试全部通过（含新增 3 个真实数据回归测试）。

## 520 份参数化数据集模糊测试（追加）

组合维度：5 种列名风格（下划线/空格/中文/驼峰/缩写）× 4 种规模（50–5,000 行）× 3 档缺失率（0/10%/40%）× 4 种金额分布（正态/对数正态/零膨胀/重尾）× 4 种日期格式，另混入退款与重复行，共 520 份。

- 崩溃：0 次；指标/用户/日期字段识别：520/520 全对。
- 发现 14 份（2.7%）RFM 文案问题：小样本或零膨胀数据下核心客群为空，输出“0.0% 人数贡献 0.0% 营收”。已修复为空客群时的诚实文案。
- 44 份零膨胀数据未触发电商模块（有效付费行不足），属预期守卫行为。
- 单份最慢 0.81 秒（冷启动），5,000 行约 0.3 秒。

## 520 份新数据真值校验（正确性/准确性/精确性）

四类场景各 130 份，每份用独立的 pandas/SciPy 计算真值逐项核对，共 2,079 项检查：

- 订单类：GMV、AOV、成交用户数、归因基期/当期/环比、帕累托占比合计 —— 全部精确吻合。
- A/B 类：转化率、显著正向/负向/不显著决策与独立双比例 Z 检验一致 —— 130/130。
- 漏斗类：顶层/底层用户数、端到端转化率、最大流失瓶颈 —— 130/130。
- 驱动因子类：发现多重比较假阳性——从多个维度里挑最小 p 值不校正时，零效应数据 13.8% 会误报“差异显著”（名义水平 5%），且差距仅约 2% 也建议分层。已加 Bonferroni 校正（α=0.05/检验维度数），误报降至 2/65≈3.1%，回到名义水平内；真实效应检出率保持 64/64。

校正后总计 2,077/2,079 项通过，剩余 2 项为统计学上不可避免的假阳性（低于 5% 名义水平）。

## 全方位大规模模糊测试（2,280 用例 × 3 轮）

六类数据形态：订单表 480（货币字符串/退款/inf/极值/脏维度/多日期格式/时区/时间戳/非法日期/混合类型/emoji 列名/单用户/全同值/高基数/50% 缺失/未来日期/百分比字符串/Categorical/重复行）、漏斗表 300（0%/100% 转化、重复事件、未知事件、乱序）、A/B 表 300（三组、SRM 失衡、全转化/零转化、Yes/No 转化列）、用户宽表 240（Telco 式 TotalCharges 空格字符串、30 个噪声特征）、退化表 360（空表、仅表头、单行、单列、纯文本、200 列、重复列名、全同值、全空列、列表单元格、超长列名、单组 A/B、货币混排）、随机杂烩表 600（随机列名/类型/值含 inf/nan/货币串）。另加：40 份报告全格式导出（HTML/Markdown/Word/CSV/ZIP）、50 万行大表（8.0 秒，GMV 精确）、200 列宽表、GBK/BOM/Excel/Parquet/分号 CSV 加载、CLI analyze/demo/refine/skills/version。

首轮：崩溃 117 例（真实崩溃：空表 KeyError、重复列名、列表单元格、Categorical 赋值）、文案异常（p=0、p=nan、inf/nan% 泄漏、漏斗下钻转化率 >100%、未知事件污染漏斗、KPI 显示 None）。

修复清单：
1. 引擎入口统一清洗：重复列名去重、Categorical 转 object、列表/字典单元格转字符串、inf→NaN、"nan"/"None" 字面量转缺失、货币/百分比/空格数字字符串自动数值化（TotalCharges 类问题一并解决，ID 列不误转）。
2. 空表（0 列）质量模块诚实返回，不再 KeyError。
3. A/B 与 SRM 的 p 值统一诚实格式（p<0.001），零方差组 p=nan 改为 p=1.00。
4. 漏斗改为序贯交集口径，步转化率永不超 100%；下钻分群转化率用用户交集计算；已知漏斗阶段存在时，未知埋点事件不再冒充末级阶段。
5. 退款单不再静默：单列退款笔数/金额/净成交额 KPI 与预警洞察。
6. 噪声驱动因子诚实文案：|ρ|<0.1 或未通过多重比较校正时明确提示“更可能是噪声”。
7. 分号/制表符/竖线分隔 CSV 自动嗅探（欧洲 Excel 导出不再解析成单列）。
8. CLI 读不到文件时友好报错退出，不再抛 traceback；归因无维度时 KPI 显示“无可用维度”而非 None。

修复后连跑两轮全新随机种子：2,280 用例 × 2，崩溃 0；文案检查剩余命中经逐条核查均为合法值（归因贡献度/环比可超 100%、100.0% 本身合法）。正确性抽查：GMV 129/129 精确，漏斗端到端转化率在阶段齐全时精确，Cohort 留存真值 55.0% 精确。导出 40/40 成功。新增 9 个回归测试，套件共 39 个全部通过。

仍未修复/已知限制：空文件与损坏 Excel 仍以异常形式报错（CLI 已友好提示，UI 需确认有捕获）；Superstore 缺失/重复口径未深挖；HTML 报告内嵌 Plotly 约 4.8MB。

## 第二轮大规模测试（修改后复测，换种子换角度）

- 全新种子模糊测试 2,100 份（beta/gamma/weibull/双峰等新分布、新列名池、千分位/单位后缀/epoch 毫秒/中文日期等新脏法，六类形态）：0 崩溃；3 份 RFM 极小核心客群占比四舍五入成“0.0% 人数”，已改两位小数显示。
- 英文报告模式 200 份：0 崩溃、0 文案异常。
- 路径测试 31 项全过：demo 确定性、run manifest（行列/模块/hash 稳定且随数据变化）、映射保存/复用、下钻 30 种组合与独立计算一致、30 份导出（HTML/Word/Markdown/zip）KPI 与引擎一致、连续多份运行无状态污染、输入表不被修改、CLI 全部子命令、zip/文件夹 refine、无 API key 降级。
- 性能：1 万行 0.3s、10 万行 2.0s、50 万行 9.6s，GMV 精确，无指数级爆炸。
- Cohort 留存真值校验：构造 55% 次期留存，输出 55.0% 精确。

本轮新发现并修复：
1. 保存的字段映射指向已改名/不存在的列时引擎 KeyError 崩溃 → 映射使用前按实际列校验，失效角色自动降级；映射 JSON 类型垃圾（数字/字符串冒充列表）也容错。
2. CLI 读坏映射 JSON 抛 traceback → 友好中文报错。
3. refine 文件夹里的小型有效 CSV（<25 字节）被误判“字节过短”跳过 → 只跳过真空文件。
4. LLM 生成 Skill 无超时（默认可挂数分钟）、空 key 报错不明确 → 60 秒超时 + 明确中文错误。
5. RFM 极小占比显示 0.0% → 两位小数。

测试套件 51 passed。累积补丁 bizlens-hardening-round2.patch（含 full-hardening + tail-fixes + 本轮修复，17 文件）已在干净 main 上验证可 apply 且 51 测试全过，用户只需 apply 这一个。

## 第三轮：64 份真实公开数据集测试（不造数据）

来源：UCI ML Repository、Olist 官方 GitHub、OWID、seaborn-data、vega-datasets、plotly/datasets、datahub(datasets org)、FiveThirtyEight。每份记录来源 URL 并逐份跑 `run_one_click_analysis`，共 3 轮（首轮发现问题、修复后复测）。

结果：引擎崩溃 0/64；文案异常仅合法的归因环比负百分比（15 份）；KPI 独立核对：质量行数 62/62、驱动因子全局均值 47/48（1 份为 0.0035 显示四舍五入为 0.00）、GMV 与正金额合计一致。

### 首轮发现并修复的 schema/数值问题

- 整数年份列被选为指标（flights/healthexp/GDP/population/OWID energy 等）→ 年份识别为时间轴，日期解析支持整数年，指标改选 passengers/Spending/Value/gdp。
- total_bill、bill_length_mm 被误认订单号 → bill 必须带 id/no 后缀。
- Olist payment_sequential、customer_zip_code_prefix、product_name_lenght 被选为指标 → 非指标列黑名单（sequential/zip/物理尺寸/坐标对/计数器），payment_value 强匹配优先。
- UCI Online Retail 只有 Quantity×UnitPrice、无金额列，GMV 只算单价 → 引擎派生行金额；StockCode 识别为商品；Country（38 类）进入维度。修复后 GMV 10,666,684.54、退款 9,290 笔单列。
- 帕累托占比分母用总 GMV、商品缺失行被 groupby 丢弃，出现“C 类 0 个贡献 12.9%” → 分母改帕累托表自身总额，C 类占比直接求和（修复后 A 类 744 个/80.0%，C 类 1,281 个/4.2%）。
- 银行营销 balance 未识别、转化列 y 未识别且一度被 default 标志抢占 → 指标词表扩充（balance/income/spending/passengers/gross/budget/cnt/gdp 等），转化列分优先级。
- 维度混入 Url/Text/ID/subject 等垃圾列 → 维度过滤自由文本与标识列，基数上限 25→50 并按业务维度名优先。
- 旧版 .xls（UCI 信用卡违约）缺 xlrd 依赖无法加载 → pyproject 增加 xlrd>=2.0.1。
- 显式指标排除近常数列（TotalCharges 常数化时不抢占 MonthlyCharges）。

### 数据集清单（64 份）

| 数据集 | 行×列 | 触发模块 | 指标 | 时间 | 来源 |
|---|---|---|---|---|---|
| seaborn_tips | 244×7 | quality,drivers | total_bill | None | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv |
| seaborn_iris | 150×5 | quality,drivers | sepal_length | None | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv |
| seaborn_diamonds | 53940×10 | quality,drivers | price | None | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv |
| seaborn_flights | 144×3 | quality,attribution,drivers | passengers | year | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/flights.csv |
| seaborn_penguins | 344×7 | quality,drivers | body_mass_g | None | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv |
| seaborn_mpg | 398×9 | quality,drivers | mpg | None | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv |
| seaborn_taxis | 6433×14 | quality,attribution,drivers | total | pickup | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv |
| seaborn_healthexp | 274×4 | quality,attribution,drivers | Spending_USD | Year | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/healthexp.csv |
| seaborn_crashes | 51×8 | quality,drivers | total | None | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/car_crashes.csv |
| seaborn_glue | 64×5 | quality,attribution,drivers | Score | Year | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/glue.csv |
| seaborn_dots | 848×5 | quality,drivers | time | None | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/dots.csv |
| seaborn_fmri | 1064×5 | quality,drivers | signal | None | https://raw.githubusercontent.com/mwaskom/seaborn-data/master/fmri.csv |
| vega_stocks | 560×3 | quality,attribution,drivers | price | date | https://raw.githubusercontent.com/vega/vega-datasets/main/data/stocks.csv |
| vega_seattle_weather | 1461×6 | quality,attribution,drivers | precipitation | date | https://raw.githubusercontent.com/vega/vega-datasets/main/data/seattle-weather.csv |
| vega_weather | 2922×7 | quality,attribution,drivers | precipitation | date | https://raw.githubusercontent.com/vega/vega-datasets/main/data/weather.csv |
| vega_gapminder | 187×5 | quality,drivers | income | None | https://raw.githubusercontent.com/vega/vega-datasets/main/data/gapminder-health-income.csv |
| vega_barley | 120×4 | quality,attribution,drivers | yield | year | https://raw.githubusercontent.com/vega/vega-datasets/main/data/barley.json |
| vega_cars | 406×9 | quality,attribution,drivers | Miles_per_Gallon | Year | https://raw.githubusercontent.com/vega/vega-datasets/main/data/cars.json |
| vega_movies | 3201×16 | quality,attribution,drivers | US DVD Sales | Release Date | https://raw.githubusercontent.com/vega/vega-datasets/main/data/movies.json |
| vega_unemployment | 1708×6 | quality,attribution,drivers | count | date | https://raw.githubusercontent.com/vega/vega-datasets/main/data/unemployment-across-industries.json |
| plotly_wind | 16×9 | quality,drivers | 1-2 | None | https://raw.githubusercontent.com/plotly/datasets/master/wind_rose.csv |
| plotly_2014gdp | 222×3 | quality | GDP (BILLIONS) | None | https://raw.githubusercontent.com/plotly/datasets/master/2014_world_gdp_with_codes.csv |
| plotly_us_agri | 50×17 | quality,drivers | total exports | None | https://raw.githubusercontent.com/plotly/datasets/master/2011_us_ag_exports.csv |
| plotly_election | 58×8 | quality,drivers | total | None | https://raw.githubusercontent.com/plotly/datasets/master/election.csv |
| plotly_finance | 506×11 | quality,attribution,drivers | AAPL.Open | Date | https://raw.githubusercontent.com/plotly/datasets/master/finance-charts-apple.csv |
| datahub_gdp | 14786×4 | quality,attribution | Value | Year | https://raw.githubusercontent.com/datasets/gdp/main/data/gdp.csv |
| datahub_population | 17460×4 | quality,attribution | Value | Year | https://raw.githubusercontent.com/datasets/population/main/data/population.csv |
| datahub_gold | 2327×2 | quality,attribution | Price | Date | https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv |
| datahub_oil | 9566×2 | quality,attribution | Price | Date | https://raw.githubusercontent.com/datasets/oil-prices/main/data/wti-daily.csv |
| datahub_co2 | 824×7 | quality,attribution,drivers | Average | Date | https://raw.githubusercontent.com/datasets/co2-ppm/main/data/co2-mm-mlo.csv |
| datahub_airport | 86592×13 | quality,drivers | elevation_ft | None | https://raw.githubusercontent.com/datasets/airport-codes/main/data/airport-codes.csv |
| datahub_covid | 161568×5 | quality,attribution,drivers | Confirmed | Date | https://raw.githubusercontent.com/datasets/covid-19/main/data/countries-aggregated.csv |
| fte_police_killings | 467×34 | quality,drivers | p_income | year | https://raw.githubusercontent.com/fivethirtyeight/data/master/police-killings/police_killings.csv |
| fte_bechdel | 1794×15 | quality,attribution,drivers | budget | year | https://raw.githubusercontent.com/fivethirtyeight/data/master/bechdel/movies.csv |
| fte_college_majors | 173×21 | quality,drivers | Total | None | https://raw.githubusercontent.com/fivethirtyeight/data/master/college-majors/recent-grads.csv |
| fte_ahca | 15×7 | quality,attribution,drivers | Favor | Start | https://raw.githubusercontent.com/fivethirtyeight/data/master/ahca-polls/ahca_polls.csv |
| fte_hate_crimes | 51×12 | quality,drivers | median_household_income | None | https://raw.githubusercontent.com/fivethirtyeight/data/master/hate-crimes/hate_crimes.csv |
| fte_nba_elo | 126314×23 | quality,attribution,drivers | pts | date_game | https://raw.githubusercontent.com/fivethirtyeight/data/master/nba-elo/nbaallelo.csv |
| fte_comic_characters | 6896×13 | quality,attribution,drivers | APPEARANCES | FIRST APPEARANCE | https://raw.githubusercontent.com/fivethirtyeight/data/master/comic-characters/dc-wikia-data.csv |
| fte_weather_check | 928×9 | quality | None | None | https://raw.githubusercontent.com/fivethirtyeight/data/master/weather-check/weather-check.csv |
| uci_adult | 32561×15 | quality,drivers | 0 | None | https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data |
| uci_wine | 178×14 | quality,drivers | 1 | None | https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data |
| uci_car | 1728×7 | quality | None | None | https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data |
| uci_mushroom | 8124×23 | quality | None | None | https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data |
| uci_abalone | 4177×9 | quality,drivers | 1 | None | https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data |
| uci_forestfires | 517×13 | quality,drivers | FFMC | None | https://archive.ics.uci.edu/ml/machine-learning-databases/forest-fires/forestfires.csv |
| uci_housing | 506×14 | quality,drivers | 0 | None | https://archive.ics.uci.edu/ml/machine-learning-databases/housing/housing.data |
| uci_heart | 303×14 | quality,drivers | 0 | None | https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data |
| uci_wholesale | 440×8 | quality,drivers | Fresh | None | https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv |
| uci_bank_full | 45211×17 | quality,drivers | balance | None | https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip |
| uci_online_retail | 541909×8 | quality,attribution,ecommerce,cohort,drivers | 成交金额(数量×单价) | InvoiceDate | https://archive.ics.uci.edu/static/public/352/online+retail.zip |
| uci_credit_default | 30000×25 | quality,drivers | LIMIT_BAL | None | https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip |
| uci_bike_sharing | 17379×17 | quality,attribution,drivers | cnt | dteday | https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip |
| uci_student | 649×33 | quality,drivers | G3 | None | https://archive.ics.uci.edu/static/public/320/student+performance.zip |
| uci_air_quality | 9357×15 | quality,attribution,drivers | CO(GT) | Date | https://archive.ics.uci.edu/static/public/360/air+quality.zip |
| uci_superconduct | 21263×82 | quality,drivers | number_of_elements | None | https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip |
| owid_energy | 23377×130 | quality,attribution,drivers | gdp | year | https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv |
| owid_covid_latest | 247×67 | quality,attribution,drivers | total_cases | last_updated_date | https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/latest/owid-covid-latest.csv |
| gh_olist_orders | 99441×8 | quality | None | order_purchase_timestamp | https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_orders_dataset.csv |
| gh_olist_customers | 99441×5 | quality | None | None | https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_customers_dataset.csv |
| gh_olist_items | 112650×7 | quality,attribution,ecommerce,drivers | freight_value | shipping_limit_date | https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_order_items_dataset.csv |
| gh_olist_payments | 103886×5 | quality,drivers | payment_value | None | https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_order_payments_dataset.csv |
| gh_olist_products | 32951×9 | quality | None | None | https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_products_dataset.csv |
| gh_olist_reviews | 99224×7 | quality,attribution | review_score | review_creation_date | https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/olist_order_reviews_dataset.csv |

未修复/已知边界：Online Retail 54 万行全流程约 31 秒（性能）；无表头 UCI 数据列名是数字、只能做质量+驱动因子；纯分类表（car/mushroom）无数值指标只出质量报告，属预期；Olist orders 无金额列只出质量报告（可考虑无指标 cohort）。

## 第四轮：117 份最新真实数据集（中国企业优先）

用户要求本轮新找 100 份、一定要最新。实际扒到 117 份：新浪财经 A股/ETF/期货行情（数据至 2026-12-21）、B站排行榜/热门、微博热搜、网易云音乐榜单（2026-12-22 当日快照）、国家统计局/央行宏观（CPI/GDP/PMI/社零/固投等至 2026 最新）、东方财富北向资金、京东评论情感数据镜像；国际补齐 World Bank 最新指标、OWID grapher、Open-Meteo 中国城市天气（2024-2026）、USGS 最近30天地震、NOAA/NASA 最新气候、MovieLens latest。腾讯财经被 WAF 拦截、网易财经 502、东财历史行情接口不通、FRED 超时，均已换源。

结果：117/117 零崩溃（修复后），文案异常 0；KPI 核对：质量行数 117/117、驱动因子全局均值 70/70、GMV 2/2；最慢单份 0.92 秒。

### 本轮发现并修复

- OWID 预期寿命数据始于 1543 年，时间跨度减法溢出 pandas Timedelta 直接崩溃 → safe_span_days 安全跨度计算（三处分析器共用）。
- 国家统计局中文期间格式“2026年11月份”“2026年第1-3季度”无法解析，宏观表丢时间轴 → 中文年月/季度解析，CPI/GDP/PMI 等恢复归因分析。
- B站 pubdate、MovieLens timestamp 是 Unix 秒级时间戳，被选为指标 → epoch 识别为时间轴且永不做指标；B站指标改选 stat.view 播放量（列名点号归一化）。
- 新房价格指数的“新建商品住宅价格指数-环比”含“商品”二字被误认商品 ID，触发无意义 GMV/帕累托 → item_id 排除纯数值度量列。

### 数据集清单（117 份）

| 数据集 | 行×列 | 来源 | 数据年份 | 触发模块 | 指标 | 时间 |
|---|---|---|---|---|---|---|
| ak_futures_gold | 4616×8 | 东方财富/新浪 via AKShare | 至2026最新 | quality,attribution,drivers | open | date |
| ak_futures_rebar | 4307×8 | 东方财富/新浪 via AKShare | 至2026最新 | quality,attribution,drivers | open | date |
| ak_fx_boc_usd | 1150×6 | 东方财富/新浪 via AKShare | 至2026最新 | quality,attribution,drivers | 中行汇买价 | 日期 |
| ak_gold_shfe | 4616×8 | 东方财富/新浪 via AKShare | 至2026最新 | quality,attribution,drivers | open | date |
| ak_macro_CPI | 227×13 | 国家统计局/央行/东财 via AKShare | 至2026最新 | quality,attribution,drivers | 全国-当月 | 月份 |
| ak_macro_GDP | 83×9 | 国家统计局/央行/东财 via AKShare | 至2026最新 | quality,attribution,drivers | 国内生产总值-绝对值 | 季度 |
| ak_macro_PMI | 227×5 | 国家统计局/央行/东财 via AKShare | 至2026最新 | quality,attribution,drivers | 制造业-指数 | 月份 |
| ak_macro_PPI | 251×4 | 国家统计局/央行/东财 via AKShare | 至2026最新 | quality,attribution,drivers | 当月 | 月份 |
| ak_macro_企业景气指数 | 87×7 | 国家统计局/央行/东财 via AKShare | 至2026最新 | quality,attribution,drivers | 企业景气指数-指数 | 季度 |
| ak_macro_固投 | 164×5 | 国家统计局/央行/东财 via AKShare | 至2026最新 | quality,attribution,drivers | 当月 | 月份 |
| ak_macro_房地产开发景气 | 326×8 | 国家统计局/央行/东财 via AKShare | 至2026最新 | quality,attribution,drivers | 最新值 | 日期 |
| ak_macro_新房价格指数 | 382×8 | 国家统计局/央行/东财 via AKShare | 至2026最新 | quality,attribution,drivers | 新建商品住宅价格指数-同比 | 日期 |
| ak_macro_社会融资 | 275×8 | 国家统计局/央行/东财 via AKShare | 至2026最新 | quality,attribution,drivers | 最新值 | 日期 |
| ak_macro_社零 | 212×6 | 国家统计局/央行/东财 via AKShare | 至2026最新 | quality,attribution,drivers | 当月 | 月份 |
| ak_northbound_hist | 2815×13 | 国家统计局/央行/东财 via AKShare | 至2026最新 | quality,attribution,drivers | 买入成交额 | 日期 |
| bilibili_popular | 250×73 | B站公开API | 2026-12-22榜单 | quality,attribution,drivers | stat.view | pubdate |
| bilibili_ranking_全站 | 100×68 | B站公开API | 2026-12-22榜单 | quality,attribution,drivers | stat.view | pubdate |
| bilibili_ranking_游戏 | 96×67 | B站公开API | 2026-12-22榜单 | quality,attribution,drivers | stat.view | pubdate |
| bilibili_ranking_科技 | 97×67 | B站公开API | 2026-12-22榜单 | quality,attribution,drivers | stat.view | pubdate |
| cn_京东_cgq666_Chinese_text_sentiment_classification_dataset_train | 4799×2 | 京东评论情感数据 GitHub镜像 | 仓库2024更新 | quality | None | None |
| movielens_movies | 9742×3 | GroupLens latest | latest版 | quality | None | None |
| movielens_ratings | 100836×4 | GroupLens latest | latest版 | quality,attribution,ecommerce,cohort | rating | timestamp |
| movielens_tags | 3683×4 | GroupLens latest | latest版 | quality,cohort | None | timestamp |
| nasa_gistemp | 147×19 | NASA GISTEMP | 至2026最新 | quality,drivers | Jan | None |
| netease_music_toplist | 66×52 | 网易云音乐API | 2026-12-22 | quality,attribution,ecommerce,drivers | trackCount | trackNumberUpdateTime |
| noaa_co2_monthly | 826×8 | NOAA | 至2026最新 | quality,attribution,drivers | month | year |
| owid_air-pollution | 63882×12 | OWID grapher | 持续更新2024/2025 | quality,drivers | Ammonia | None |
| owid_annual-co2-emissions-per-country | 30219×4 | OWID grapher | 持续更新2024/2025 | quality,drivers | Annual COâ emissions | None |
| owid_child-mortality | 17066×4 | OWID grapher | 持续更新2024/2025 | quality,attribution | Under-five mortality rate (selected) | Year |
| owid_co-emissions-per-capita | 27238×4 | OWID grapher | 持续更新2024/2025 | quality,drivers | COâ emissions per capita | None |
| owid_energy-consumption-by-source-and-country | 11897×12 | OWID grapher | 持续更新2024/2025 | quality,attribution,drivers | Other renewables | Year |
| owid_gas-consumption-by-country | 11636×4 | OWID grapher | 持续更新2024/2025 | quality,attribution | Gas | Year |
| owid_gdp-per-capita-worldbank | 7445×5 | OWID grapher | 持续更新2024/2025 | quality,attribution,drivers | GDP per capita | Year |
| owid_human-development-index | 7073×5 | OWID grapher | 持续更新2024/2025 | quality | None | Year |
| owid_life-expectancy | 21565×4 | OWID grapher | 持续更新2024/2025 | quality,attribution | Life expectancy | Year |
| owid_median-age | 38203×5 | OWID grapher | 持续更新2024/2025 | quality,attribution | Median age | Year |
| owid_oil-consumption-by-country | 11924×4 | OWID grapher | 持续更新2024/2025 | quality,attribution | Oil | Year |
| owid_per-capita-energy-use | 11281×4 | OWID grapher | 持续更新2024/2025 | quality,attribution | Total energy supply | Year |
| owid_plastic-waste-per-capita | 186×4 | OWID grapher | 持续更新2024/2025 | quality | Per capita plastic waste | Year |
| owid_population-density | 76576×4 | OWID grapher | 持续更新2024/2025 | quality,drivers | Population density | None |
| owid_population | 58824×4 | OWID grapher | 持续更新2024/2025 | quality,drivers | Population | None |
| owid_share-electricity-renewables | 7615×4 | OWID grapher | 持续更新2024/2025 | quality,attribution | Renewables | Year |
| owid_solar-energy-consumption | 8536×4 | OWID grapher | 持续更新2024/2025 | quality,attribution | Solar | Year |
| sina_etf_sh510300_沪深300ETF | 1000×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_etf_sh518880_黄金ETF | 1000×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_etf_sz159915_创业板ETF | 1000×10 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_futures_AL0_沪铝 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_AP0_苹果 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_CF0_棉花 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_CU0_沪铜 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_I0_铁矿石 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_J0_焦炭 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_JM0_焦煤 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_M0_豆粕 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_MA0_甲醇 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_NI0_沪镍 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_P0_棕榈油 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_SC0_原油 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_SR0_白糖 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_TA0_PTA | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_futures_Y0_豆油 | 1200×8 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | open | date |
| sina_stock_sh600036_招商银行 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sh600276_恒瑞医药 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sh600519_贵州茅台 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sh600900_长江电力 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sh601012_隆基绿能 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sh601318_中国平安 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sh601899_紫金矿业 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sh688981_中芯国际 | 955×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sz000001_平安银行 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sz000333_美的集团 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sz000858_五粮液 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sz002230_科大讯飞 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sz002415_海康威视 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sz002594_比亚迪 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| sina_stock_sz300750_宁德时代 | 961×9 | 新浪财经 via AKShare | 2023-2026最新 | quality,attribution,drivers | amount | date |
| usgs_quakes_month | 10879×22 | USGS feed | 2026-12最近30天 | quality,attribution,drivers | mag | time |
| wb_cereal_yield | 5623×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_child_mortality_wb | 6100×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_co2_per_capita | 6275×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_education_spending | 4524×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_electricity_access | 6550×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_exports_gdp | 5765×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_external_debt | 3379×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_fdi | 6285×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_female_labor | 6096×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_forest_area | 6426×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_gdp | 6688×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_gdp_per_capita | 6688×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_gov_consumption | 5431×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_health_spending | 5716×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_immunization | 6005×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_internet_users | 5939×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_life_expectancy | 6625×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_literacy | 2001×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_merch_exports | 6487×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_merch_imports | 6475×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_mobile_subs | 6366×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_pm25 | 5952×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_pop_density | 6479×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_pop_growth | 6889×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_poverty | 2220×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_primary_enroll | 5598×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_renewable_energy | 5710×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_reserves | 4482×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_savings | 4938×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_under5_mortality | 6100×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_unemployment | 6096×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_urban_pop | 6890×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| wb_water_resources | 5281×4 | World Bank API | 2000-2025最新发布 | quality,attribution | value | year |
| weather_beijing | 1085×5 | Open-Meteo | 2024-2026 | quality,attribution,drivers | temperature_2m_max | time |
| weather_changchun | 1085×5 | Open-Meteo | 2024-2026 | quality,attribution,drivers | temperature_2m_max | time |
| weather_chengdu | 1085×5 | Open-Meteo | 2024-2026 | quality,attribution,drivers | temperature_2m_max | time |
| weather_harbin | 1085×5 | Open-Meteo | 2024-2026 | quality,attribution,drivers | temperature_2m_max | time |
| weather_shanghai | 1085×5 | Open-Meteo | 2024-2026 | quality,attribution,drivers | temperature_2m_max | time |
| weather_shenzhen | 1085×5 | Open-Meteo | 2024-2026 | quality,attribution,drivers | temperature_2m_max | time |
| weibo_hotsearch | 51×22 | 微博热搜API | 2026-12-22 | quality,drivers | num | None |

未修复/边界：京东情感文本、MovieLens movies/tags、OWID HDI 无数值指标只出质量/cohort（预期）；期货指标选 open 而非 close（可接受）；东财/腾讯/网易部分接口被源站拦截，行情改走新浪。


## 追加轮次：国内大厂 37 份 + 国内外 137 份（2026-12-22）

- 国内大厂 37 份：B站/微博/百度/头条/网易云/豆瓣榜单、阿里淘宝用户行为 10 万行、新浪 A股/期货、腾讯/百度/东财行情、国家统计局/央行宏观。37/37 零崩溃，文案异常 0，KPI 抽查 72/72。发现并修复 7 个 Schema 问题（热度 index、评分 rate、净值、popularity 指标优先；序号/rank/封面尺寸不误选；YYYYMM/YYYYMMDD 紧凑日期；item_id/category_id 识别；亚日级 Cohort）。
- 国内外 137 份（国内 64 + 国外 73，最新优先）：零崩溃、零文案异常。发现并修复归因口径问题（价格类指标均值聚合、面板同口径对比、异常检测原生频率、毫秒 epoch/month 误选、YYYY.M 日期、净流入强匹配、close 优先、快照谨慎提示、极端百分比守卫）。修复后 137 份全量复跑零崩溃零异常。
- 累计真实公开数据集验证：181 + 37 + 137 = 355 份。

## 追加轮次：国内外 146 份（2026-12-22，国内 78 + 国外 68）

- 国内 78 份：A股/港股大厂/期货/ETF/指数新标的、宏观官方、榜单快照、天气。零崩溃，KPI 抽查全一致，行情指标全选 close。
- 国外 68 份：OWID/World Bank/FRED 新指标、Yahoo/Binance 新标的、USGS/NOAA/Open-Meteo/Wikimedia 等。零崩溃，文案异常 0，KPI 抽查 99 项全过。
- 发现并修复：归因对比期走回最初两期（年频数据 active_days 中位数为 1 误判末期不完整）、单序列水平指标（VIX/汇率/金价/空气质量）求和假趋势、趋势表 inf、异常检测近零期望离谱偏离、YR 年份误选指标、用户数列误判 user_id、非金额指标误触发电商 GMV、指标全缺失周期 nan% 标题。
- 累计真实公开数据集验证：355 + 146 = 501 份；回归测试 103 个。
