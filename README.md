<div align="center">

# yg_quant

**A 股日频多因子研究与组合回测平台**

从行情入库、因子计算、网页评估，到约束组合回测、归因和迅投 QMT 实盘桥接。

仅供研究使用，不构成投资建议。

[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](requirements.txt)
[![pip](https://img.shields.io/badge/package%20manager-pip-blue)](requirements.txt)
[![status](https://img.shields.io/badge/status-research%20only-orange)](#)
[![primary](https://img.shields.io/badge/primary-A--share%20long--only-informational)](#)

[安装](#安装) · [更新行情](#更新行情) · [更新因子](#更新因子) · [网页](#网页) · [因子评估](#因子评估) · [股票池](#股票池) · [策略回测](#策略回测) · [可拓展](#可拓展) · [贡献指南](CONTRIBUTING.md)

</div>

实盘把同一套 `score` 写成 QMT 可读的 JSON。内置小市值策略作参考：周五收盘给名单，下个交易日开盘成交；因子 TopK 仅作为策略实现的演示。入口一律 `python -m`，各命令加 `--help` 可看当前参数。

## 效果展示

**因子总览**

![因子总览](docs/screenshots/factor-eval.jpg)

**深度报告**

![深度报告](docs/screenshots/factor-detail-1.png)

![深度报告分层](docs/screenshots/factor-detail-2.png)

![深度报告多空](docs/screenshots/factor-detail-3.png)

**策略回测**

![小市值回测净值](docs/screenshots/backtest-nav.jpg)

**业绩归因**

![收益树](docs/screenshots/attribution-tree.png)

![十风格贡献](docs/screenshots/attribution-style.png)

## 目录

| 包 | 功能 |
|----|--------|
| `DailyUpdates` | 行情入库、因子增量 |
| `FactorEvaluates` | 因子评估 |
| `StyleCrowding` | 风格拥挤 |
| `frontend` / `App` | 网页与后端 |
| `StrategyEngine` | 回测、仓位、实盘桥、归因 |
| `FactorPreprocess` | 策略自行组合的截面预处理 |
| `Strategies` | 策略 |
| `Universes` | 股票池 |
| `qmt_scripts` | 拷进迅投 QMT 的脚本 |

## 安装

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

拉行情需要 `TUSHARE_TOKEN`，写进 `.env` 即可。前端：`cd frontend && npm install`。

数据默认在仓库根 `data/`，已 gitignore。环境变量一览见文末。

## 更新行情

```powershell
python -m DailyUpdates.data_fetcher.main_scheduler
```

空库从 `20050101` 重建，之后按最后交易日增量。增删数据集改 [`main_scheduler.py`](DailyUpdates/data_fetcher/main_scheduler.py) 里的 `dataset_config`。默认 Tushare；也可把 `data_source` 改成 `Akshare`。

### 更新中断后如何恢复

重新运行原来的调度命令。初始化期间，`yg_quant.db.initial.json` 保存起点、配置摘要和各辅助数据集完成日期。使用原配置续传，完成后自动清除进度文件。行情按交易日写入，已写入的日线会保留。历史日历和前瞻日历分段刷新，本地用日期索引检查整日缺失，指数行及停牌占位行不能代替有效股票日线。

Tushare 历史必填行情返回空表或发生可重试异常时，每个数据集最多尝试 61 次，每次间隔 1 秒。当天日线未就绪可跳过。历史交易日重试耗尽会记录日期，继续下载其余交易日，本轮不会发布不完整的行情投影。单个标的或字段缺失仍需单独检查。

旧版本中途失败且没有配置快照或注册表的库，可在核对原始数据源、下载起点及配置后使用 `python -m DailyUpdates.data_fetcher.main_scheduler --resume-initial` 接管。已有进度文件时直接运行正常命令。

如旧库保留 `up_limit_stk_limit`、`down_limit_stk_limit` 后缀列，备份后可一次性执行 `python -m DailyUpdates.data_fetcher.main_scheduler --repair-limits`。此命令只用已有正数限价修正主列并登记投影变更。之后运行正常调度发布投影。如已用其他来源更正历史价格，请先核对旧后缀列是否仍然适用。

SQLite 的 `market_data` 是唯一底账；调度器写库成功后，会原子发布
`market_projection/` 中的股票日频 float64 面板，供因子、评估和回测快速读取。
如果新股只追加到股票列末尾，且上市和退市变更都不影响已发布的行，更新器只追加新增交易日的行情。历史行情修订、列顺序变化或历史行宽变化会触发全量重建。每次发布独立保存交易日、股票列和退市记录，最后切换 `CURRENT`。旧版投影仍可读取。

指数、ETF、财务和事件数据仍直接读取 SQLite。投影缺失、落后或损坏时读取会明确失败；
可用以下命令从底账全量重建：

```powershell
python -m DailyUpdates.storage.market_projection --rebuild
```

| 参数 | 含义 |
|------|------|
| `--start YYYYMMDD` | 可选起点。空库仍从 `20050101` 起；有库时与最后交易日取较晚者。也可用 `YG_QUANT_START_DATE`。 |

截止日用环境变量 `YG_QUANT_END_DATE`，默认当天。

库里是未复权价加一列 `adj_factor`。读的时候默认后复权：`原始价 × adj_factor`。对照原始价设 `YG_QUANT_PRICE_ADJUST=none`。

## 更新因子

```powershell
python -m DailyUpdates.factor_updates.factor_updater
python -m DailyUpdates.factor_updates.factor_updater --only "style_*"
python -m DailyUpdates.factor_updates.factor_updater --only "emotion_*,risk_*,technical_*,momentum_*"
python -m DailyUpdates.factor_updates.factor_updater --only "quality_*,basics_*,growth_*,pershare_*"
python -m DailyUpdates.factor_updates.factor_updater --only lgbm_combo_8
python -m DailyUpdates.factor_updates.factor_updater --rebuild
```

改过实现或复权口径后必须 `--rebuild`，再重跑全库评估。因子放在 `DailyUpdates/factor_updates/factors/`，继承 `BaseFactor`。合成因子声明 `factor_dependencies`，更新器先算子因子；`--only` 会自动带上依赖。`lgbm_combo_8` 用 LambdaRank（lookback=252、horizon=20、blend=1.0、smooth=0.8）。它保留两端优先抽样，每个截面最多 512 只，回测抽样参数不影响入库。该因子每 20 个交易日重拟合，中间日向前填充，写入后可当普通因子看 IC。

| 参数 | 含义 |
|------|------|
| `--rebuild` | 全量重算并覆盖已有序列。等价 `YG_QUANT_FACTOR_REBUILD=1`。 |
| `--only` | 只更新这些因子，逗号分隔，支持 `style_*` 这种前缀。也可用 `YG_QUANT_FACTOR_ONLY`。 |
| `--workers` | 计算线程数，默认 `8`。写入线程另由 `YG_QUANT_FACTOR_WRITE_WORKERS` 控制。 |

## 网页

```powershell
python -m App
```

```powershell
cd frontend
npm run dev
```

打开 `http://127.0.0.1:5173`。评估和回测的日志看跑 `python -m App` 的终端。

## 因子评估

远期收益：`fwd_ret_Nd[T] = open[T+1+N] / open[T+1] - 1`。默认 IC / RankIC 是 N=5；`ic_20` / `rank_ic_20` 用 N=20 的累计远期收益，给 20 日调仓筛因子。`ic_decay_20d` 只是把 5 日标签往后挪 20 日，不是 20 日持有期 IC。

```powershell
python -m FactorEvaluates.run_batch --start 2010-01-01
```

默认**不**组装 `X_T`，也**不**跑 `exposure` / `pure_ic` / `attribution`。需要时显式加：

```powershell
python -m FactorEvaluates.run_batch --start 2010-01-01 --xt
python -m FactorEvaluates.run_batch --xt-full --metrics exposure,pure_ic,attribution
python -m FactorEvaluates.run_batch --xt-full --metrics attribution --style-weighting equal
```

| 参数 | 默认 | 含义 |
|------|------|------|
| `--start` | `2010-01-01` | 评估起点 |
| `--end` | 行情最后交易日 | 评估终点（不是 trade_calendar 里尚未拉行情的未来开市日） |
| `--universe` | `all` | 股票池，与回测相同 |
| `--horizon` | `5` | 远期收益天数 N |
| `--batch-size` | `32` | 每批因子数上限，启动预算不足时自动缩小 |
| `--n-workers` | `0` | 日度进程数，`0` 自动选择，正数指定上限并关闭主动扩容 |
| `--memory-target` | `0.85` | 自动调度的整机目标占用比例 |
| `--memory-reserve` | `0.10` | 最低预算预留比例，至少 0.10，与目标之和须小于 1 |
| `--no-adaptive-workers` | 关 | 停止主动扩容，仍可因内存压力降并发 |
| `--xt` | 关 | 风格暴露和纯化 IC，省略行业 |
| `--xt-full` | 关 | 加入申万一级行业，支持独立运行风格归因 |
| `--style-weighting` | `market_cap` | 市场风格收益回归按市值加权，`equal` 为等权 |
| `--run-id` | 自动 | 这次全库评估的目录名 |

### 批量评估的内存预算

自动模式按评估期内曾入池的所有股票估算数组大小，仍按当日成分计算。多进程分块读取因子并直接填入共享内存。调度同时检查可用物理内存和 Windows 剩余提交额度，任一不足都会限制并发。单进程和单因子仍无法满足预留要求时，程序会提示释放内存。

首批直接计算有效结果。日度计算期间约每 3 秒采样，批次之间根据进程私有内存、CPU 利用率和吞吐量调整进程数。一次最多增加两个进程，同等批量下加进程导致吞吐下降超过 5% 时回退。其他程序突发占用或采样间隔内的峰值仍可能短暂突破预算。

多进程日度计算检测到余量低于预留比例时，会在交易日边界暂停，内存恢复后继续剩余日期。压力持续或同批再次触发时释放进程池，转为单进程。释放后等待 30 秒仍无法满足单进程预算时，任务会报错退出。

每批的实际进程数、最低可用内存、CPU、吞吐和采样耗时写入 `meta/run.json` 的 `resource.batches`。如需留出更多内存，可将目标调至 80%，预留至少 15%。

```powershell
python -m FactorEvaluates.run_batch --start 2020-01-01 --universe zz1000 --horizon 5 --xt-full --memory-target 0.80 --memory-reserve 0.15
```

### 风格暴露和归因

[RiskModel](RiskModel/) 负责截面预处理、含行业固定效应的回归和收益分解。评估端传入 T 日风格、标准化信号和远期收益，回测端传入期初持仓、上期已知基准权重和后复权收盘收益。两者的收益区间、组合权重和对账目标各自独立。

- `exposure` 和 `pure_ic` 使用 T 日可见信息做信号回归。原始 `beta_*` 保留股票池标准化单位，`std_beta_*` 乘以该信号实际有效样本内的风格标准差。跨风格比较时，后者表示控制其他变量后的敏感度，仍受共线性影响。行业系数是相对基准行业的差异。
- `attribution` 先在股票池中估计市场风格收益，再在信号、暴露和远期收益都有效的股票上计算隐含权重 `w = z(signal) / N`。组合暴露为 `X.T @ w`。特异贡献直接用权重与股票回归残差计算。单因子和批量都支持参数 `style_weighting`。
- 每日满足 `factor_return = attr_style + attr_industry + residual + sample_effect`。`factor_return` 为标准化信号的原始斜率，`covered_return` 为共同样本斜率，`sample_effect` 记录两者之差。`explained` 已含风格和行业。`residual` 是模型特异贡献，不保证具有预测力。
- `attr_count`、`attr_coverage`、`model_count`、`model_rank`、`model_columns` 和 `attr_error` 分别记录共同样本数、覆盖率、市场回归样本数、秩、有效列数和分解误差。样本不足或秩不足时归因留空。各累计贡献只纳入成功归因的日期，多日窗口可能重叠，累计值不能用作策略净值。
- 回测报告按期保存持仓和基准的绝对权重覆盖率。有收益但缺模型暴露的股票单列未覆盖贡献。基准权重缺失、缺价或模型收益与账本不一致时，未对齐的部分留在账本与模型差异中。

历史结果不会自动改写。请重新运行相关评估和快照归因，无需重建基础行情或因子库。批量结果中 `meta/run.json` 的 `shared_daily_keys` 列出按市场共享的日序列，Parquet 只保存一列 `__market__`。通过 `FactorEvaluates.query.factors.factor_series` 读取时兼容新旧格式。

### 分层形态

单因子和全库评估均支持 `factor_shape`。它只使用所有分组与股票池等权基准均有收益的日期。

| 字段 | 含义 |
|------|------|
| `shape_days` | 共同有效交易日数 |
| `mono_score` | 各组全期平均远期收益与组序的 Spearman 相关。原有 `monotonicity` 先逐日计算相关，再取均值 |
| `long_contribution` | 高分组相对基准的超额收益除以高低组价差 |
| `directional_long_contribution` | 秩单调性为正时选最高组做多，为负时选最低组做多，按该方向计算多头贡献。方向不明或两端价差接近零时留空 |

全期方向只用于样本内描述。旧评估结果不会自动增加这些字段，升级后需重新评估。新指标放进 `FactorEvaluates/metrics/`。

### 搜索因子组合

下面的例子把行情截到 2023 年末，预留足够的交易日让 5 日收益标签实现。评估的 `--end` 限制信号日，组合搜索的 `--end` 默认还限制行情日。

```powershell
python -m FactorEvaluates.run_batch --start 2016-01-01 --end 2023-12-15 --horizon 5 --metrics rank_ic,factor_shape --run-id screen_2023
python -m tools.combo_screen --start 2016-01-01 --end 2023-12-29 --horizon 5 --eval-run screen_2023 --seed 42 --rounds 3 --out combo_2023.json
```

- 未指定 `--eval-run` 时，按计算时间选择最新的兼容评估。股票池、持有期与复权口径须一致，主标签使用的最后行情日不得超过截止日。需要分别指定时，用 `--end` 限制信号日、`--as-of` 限制可用行情日。未成熟的信号会被裁掉。
- 默认初筛要求 RankIC 均值、RankIC IR 和秩单调性方向一致，绝对值分别至少为 0.02、0.20 和 0.80。可用 `--no-eval-pool --only "alpha*"` 跳过初筛并限定候选。缺少截止日元数据的旧评估不能直接用于初筛。
- 搜索按日去极值和标准化，从费后多头收益过线的因子中随机选起点，再把候选对已入选的全部因子做截面回归。残差的正反向费后 RankIC 由 `--ic-min` 和可选的 `--icir-min` 筛选。默认单线程，内存充足时可调大 `--workers`。
- 每行输出一个带方向的因子列表，负号表示反向。`--out` 保存实际随机种子、候选、评估来源和每轮入选记录。搜索属于样本内筛选，请在截止日之后的独立区间验证。
- 分层和组合筛选按换手近似扣费，默认买入 10 bp、完整买卖 25 bp。组合的费后 RankIC 把实施成本分配给新进入顶组的股票。这里没有逐笔最低佣金，实际成交和费用以回测账本为准。

## 股票池

评估、回测、实盘、风格拥挤共用 `--universe`，不改底层数据。规则按当时信息：ST 用历史简称，指数用最近成分快照。

内置：`all`，指数 `hs300` / `zz500` / `zz1000` / `sz50` / `cyb` / `zzhz` / `sme` / `kcb50`，板块 `main` / `gem` / `star` / `bse`。新池在 `Universes/` 加一个 `Universe` 子类。

## 策略回测

[费后主动特异收益研究](docs/specific-research.md) 介绍 `--specific-report`、单因子筛选、持仓缓冲、换仓成本门槛和三种风险约束策略。

信号在收盘 T 可得，目标仓位 T+1 开盘成交。策略只实现 `score(ctx) -> TargetHoldings`。股票按原价成交，收盘净值用于绩效与归因，另存成交后的开盘净值。CLI、Web 和 Python 共用 `run_backtest`。

**升级已有研究库**时，先备份旧因子和评估结果。财报修订、百分比字段和模型标签的口径已经改变。`lgbm`、`lgbm_tc` 与 `lgbm_combo_8` 共享的新默认值为 `blend=1.0`、`smooth=0.8`。已有 `lgbm_combo_8` 历史数据也需重建。请在后复权口径下运行 `python -m DailyUpdates.factor_updates.factor_updater --rebuild` 并重新评估。增量更新不会修正已经写出的历史值。原始库若只保留最终修订版，重建也无法还原缺失的历史公告。

```python
from StrategyEngine import run_backtest

run = run_backtest(
    strategy="topk", factor="alpha001", n=50, start="2023-01-01",
    rebalance="20", delist_mode="zero", save=False,
)
print(run.metrics)
print(run.equity.tail())
print(run["skips"], run["fallbacks"])
```

`run.trades`、`run.positions` 和 `run.events` 分别提供成交记录、每日非零持仓和账本流水。保存时默认使用 Parquet 和 JSON。指定 `--out run.csv` 可将净值与成交导出为 CSV，持仓和事件仍用 Parquet。读取旧版快照时只能根据成交估算持仓，送转和强制退出可能无法还原。

**多次调参**

同一 Python 进程中可以显式复用最近一次加载的面板。每轮重新创建策略、模型、可见数据窗口和组合账本。只比较指标时，设置 `save=False, result_mode="metrics"` 可跳过明细采集和写盘。

```python
from StrategyEngine import BacktestDataset, run_backtest

dataset = BacktestDataset()
for n in (30, 50, 80):
    run = run_backtest(
        strategy="lgbm_barra", factors=["alpha040", "alpha074"], label="resid",
        universe="zz1000", start="2023-01-01", n=n, dataset=dataset,
        rank_sampling="full", n_jobs=4, save=False, result_mode="metrics",
    )
    print(n, run.metrics)
dataset.clear()
```

日期范围、股票池、预热长度、行情字段或因子列表改变会重新加载。复用时检查数据库、行情投影指针和相关因子文件的大小与修改时间。建议在数据更新结束后串行调参。手工替换同大小且保留时间戳的数据文件后，请调用 `dataset.clear()`。

**LightGBM 排序训练**

- `lgbm_barra` 默认 `--label resid`。对 T+1 开盘至 T+1+H 开盘的后复权收益，以 T 日风格和行业做市值加权回归，使用残差分档。普通 `lgbm` 仍使用持有期收益分档。
- `--rank-sampling full` 默认保留每个训练截面的全部有效股票。日期步长仍为 `max(1, horizon // 4)`，最多 80 个有效交易日截面。树模型内部仍按 0.8 的比例抽样。主排序模型保持五档标签。
- `--rank-sampling stratified` 在分档后按档随机抽取，`--rank-sampling tails` 优先保留两端。两者默认 `--group-cap 512`，全量模式忽略该上限。`--n-jobs 4` 设置单个模型线程数。以上选项适用于 `lgbm`、`lgbm_barra`、`lgbm_tc`、`lgbm_sn`、`lgbm_snp` 和 `lgbm_index_enhance`。`lgbm_snp` 的上限按每日市值分组分别生效。
- 归因仍导出完整 JSON，同时生成 `*_attribution.json.view` 供历史列表和图表读取。精简文件缺失或失效时回读完整报告。旧版归因在首次检查时仍需解析完整文件。

**研究口径**

- 财报按公告日的下一交易日生效。迟到的更正只影响此后的结果。同行比较只使用计算时已经披露的同报告期样本。
- 股票 `ctx.market("close")` 取当日原价。`ctx.history("close", 252, columns=[0, 2])` 只读取选中标的并默认后复权。原价历史可传 `adjust="none"`。自建数组面板需自行提供 `extra_market={"adj_factor": ...}`，未提供时沿用输入口径。
- ICIR 与机器学习的基础收益标签为 `open[T+1+H] / open[T+1] - 1`，仅用退出开盘价已经可见的样本。风险收益序列使用后复权收盘价。
- ETF 以原价撮合。用当日 `pre_close` 与上一交易日 `close` 推断大幅折算，较大价格除以较小价格达到 1.15 且小于 20 时按比例调整隔夜份额，研究窗口同步后复权。缺少对应价格时不推断。该方法可能漏掉小幅折算，无法区分数据异常和真实折算。
- 开盘时先判定涨跌停是否可成交，再按有效涨跌停价约束滑点后的成交均价，并据此计算费用。
- 现金分红和送转在除权日开盘前入账。停牌沿用最近估值并扣除除权影响。退市在生效时处理剩余持仓，`zero` 回收零元，`last_price` 使用经期间除权处理的最后有效开盘价，扣卖出佣金及印花税。两者均为模拟假设，未处理换股或后续追偿。

**缺值与策略动作**

原始因子保留 NaN。常规排名策略只在有效候选中排序，候选不足时按实际入选数分配。无有效分数时 `TargetHoldings.hold(ctx, "no_valid_factor")` 保留股数，下个调仓日重试。需要主动清仓用 `TargetHoldings.flat(ctx)`，强制按权重再平衡用 `TargetHoldings.rebalance(ctx, weights)`。旧策略返回 `None` 或全零仍代表空仓。

每个因子的已处理日期、有效值日期、覆盖率和缺值日可查 `run["source"]["factors"]`，旧库缺少处理进度时标为 `unknown`。可按策略在每一个交易日独立处理 N 或 N×K 截面，训练和预测复用相同的变换。以下示例显式选择中位数填充。

```python
from functools import partial
from FactorPreprocess import Pipeline, cs

transform = Pipeline(cs.mad, partial(cs.fill, method="median"), cs.zscore)
# 在 score(ctx) 中调用 transform(ctx.factor("alpha001"), mask=ctx.universe())
```

还可选择 `cs.quantile`、`cs.rank_pct`、`cs.residualize`，以及常量、均值或行业中位数填充。整组都缺失时均值和中位数填充保留 NaN。

```powershell
python -m StrategyEngine --mode backtest --start 2010-01-01 --factor alpha001 --n 50
python -m StrategyEngine --mode backtest --strategy equal --factor chip_low_deposit,alpha074 --n 50 --rebalance 20
python -m StrategyEngine --mode backtest --strategy icir --factor alpha001,alpha002,-turnover --n 50 --rebalance 20
python -m StrategyEngine --mode backtest --strategy lgbm --factor chip_low_deposit,alpha074 --n 50 --rebalance 20
python -m StrategyEngine --mode backtest --strategy small_cap --start 2023-01-01
python -m StrategyEngine --mode backtest --strategy small_cap --allocator min_vol
python -m StrategyEngine --mode live --strategy small_cap --cash 500000 --account 资金账号
python -m StrategyEngine --mode attribute --run small_cap_20260902_120000
```

`--mode` 必填。`equal`：各因子截面 z 等权平均后 Top N，作合成基准。`icir`：滚动 RankIC 的 ICIR 加权合成后再 Top N（负 ICIR 置 0）。`lgbm`：已实现持有期上用 LambdaRank 学截面排序，预测分与等权 z 混合后再 Top N。前缀 `-` 表示取负。策略自己的参数写在 `cli_fields` 里，CLI 启动时按 `--key` 自动登记（下划线变连字符，如 `anti_tail` → `--anti-tail`），默认值由该策略的 `from_cli` 处理。`python -m StrategyEngine --help` 列出当前已发现项。实盘写出 `data/strategy_runs/live/qmt_orders.json`，客户端脚本见 [`qmt_scripts/`](qmt_scripts/README.md)。归因读已有回测快照，不重跑策略。也可 `python -m StrategyEngine.attribution --run <快照id>`。

**通用**

| 参数 | 默认 | 含义 |
|------|------|------|
| `--mode` | 必填 | `backtest` 开盘撮合；`live` 写 QMT JSON；`attribute` 读某次回测做归因 |
| `--strategy` | `topk`（若存在） | `Strategies/` 里已发现的策略 |
| `--start` / `--end` | `2010-01-01` / 行情最后交易日 | 回测区间 |
| `--universe` | `all` | 股票池 |
| `--allocator` | `equal` | 候选选出后的权重。可选 `min_vol`、`max_sharpe`、`max_quadratic_utility`、`efficient_return`、`efficient_risk`、`multiobjective`、`min_l2`、`min_semivariance`、`min_cvar`、`min_cdar`、`hrp` |
| `--cash` | `1000000` | 回测初始资金；实盘是分配给该策略的资金 |
| `--commission` / `--stamp` | `0.0001` / `0.0005` | 股票逐笔计算佣金，卖出另加印花税 |
| `--min-commission` / `--slippage` | `5` / `0.0009` | 每笔非零成交的最低佣金（元）和成交价滑点 |
| `--delist-mode` | `zero` | 退市回收假设，可选 `last_price` |
| `--result-mode` | `standard` | `metrics` 仅净值与指标，无法归因。标准模式保留账本，`full` 另存每日策略目标 |
| `--benchmark` | 沪深300 | 基准指数默认随股票池选择，`--no-benchmark` 关闭 |
| `--out` | 自动 | 回测净值 Parquet 或 CSV，归因报告 JSON 路径 |

**策略参数**由各策略的 `cli_fields` 声明。新策略加字段只需改策略类。

**仓位优化**（`--allocator` 不是 `equal` 时）

| 参数 | 默认 | 含义 |
|------|------|------|
| `--allocator-lookback` | `252` | 收益回看交易日 |
| `--max-weight` | `1` | 单票上限，`1` 表示不限制 |
| `--mu-model` | `geometric` | 需要 μ 时：`geometric` / `arithmetic` / `ema` |
| `--risk-free-rate` | `0.02` | `max_sharpe` 年化无风险利率 |
| `--risk-aversion` | `1` | `max_quadratic_utility` 的风险厌恶 |
| `--target-return` | μ 的 60% 分位 | `efficient_return` 目标年化收益 |
| `--target-volatility` | 等权波动 × 1.15 | `efficient_risk` 目标年化波动 |
| `--l2-gamma` | `0.1` | `multiobjective` / `min_l2` 的 L2 系数 |
| `--tc-rate` | `0.001` | `multiobjective` 换手惩罚 |
| `--tail-confidence` | `0.95` | `min_cvar` / `min_cdar` 的 β |

**实盘 / 归因**

| 参数 | 含义 |
|------|------|
| `--account` | 写入 JSON 的 QMT 资金账号 |
| `--qmt-json` | 对接 JSON 路径，默认 `data/strategy_runs/live/qmt_orders.json` |
| `--run` | `attribute`：快照 id 或 JSON 路径 |

`python -m StrategyEngine.attribution` 只有 `--run`（必填）和 `--out`。

新策略、新分配器怎么加，见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 可拓展

数据源、因子、指标、股票池、策略都是放对目录、继承基类就会被扫到。仓位分配器还要在 `REGISTRY` 登记一行。

| 要加 | 放哪里 |
|------|--------|
| 数据源 | `DailyUpdates/data_fetcher/data_sources/` |
| 数据集 | `main_scheduler.py` 的 `dataset_config` |
| 因子 | `DailyUpdates/factor_updates/factors/` |
| 评估指标 | `FactorEvaluates/metrics/` |
| 股票池 | `Universes/` |
| 策略 | `Strategies/` |
| 仓位分配 | `StrategyEngine/allocators/` |

## StyleCrowding

```powershell
python -m StyleCrowding run --start 2018-01-01
python -m StyleCrowding incremental
```

| 子命令 | 参数 | 含义 |
|--------|------|------|
| `run` | `--start` / `--end` | 全量或指定区间，默认从 `2018-01-01` 到日历末日 |
| `run` | `--universe` | 股票池，默认 `all` |
| `run` | `--skip` | 跳过指标，如 `pairwise` |
| `run` | `--group` | 只跑这些分组，如 `10 5` |
| `run` | `--orientation` | `positive` / `reverse` |
| `incremental` | `--end` / `--skip` | 从上次发布的最后一天接着算 |

网页：**因子分析 → 风格拥挤**。详见 [`StyleCrowding/README.md`](StyleCrowding/README.md)。

## 测试

```powershell
python -m pytest tests FactorEvaluates/tests tools/combo_screen
```

Akshare 真实接口默认跳过，设 `AKSHARE_LIVE=1` 才跑。

## 第三方

- Alpha101 按 Kakushadze, *101 Formulaic Alphas*, 2016（[arXiv:1601.00991](https://arxiv.org/abs/1601.00991)）。
- 风格轴是研究用实现，不是 MSCI 官方因子。

---

## 附录

### 数据目录

```text
data/
  yg_quant.db
  market_projection/
  factors/
  factor_eval/
  style_crowding/
  strategy_runs/
    backtest/
    live/
```

覆盖顺序：构造参数 > 环境变量 > `data/`。

| 变量 | 默认 |
|------|------|
| `YG_QUANT_DATA_DIR` | `<仓库根>/data` |
| `YG_QUANT_DB_PATH` | `<数据根>/yg_quant.db` |
| `YG_QUANT_MARKET_PROJECTION_DIR` | 库同级 `market_projection/` |
| `YG_QUANT_FACTOR_DIR` | 库同级 `factors/` |
| `YG_QUANT_EVAL_DIR` | 库同级 `factor_eval/` |
| `YG_QUANT_STYLE_CROWDING_DIR` | `<数据根>/style_crowding/` |
| `YG_QUANT_START_DATE` / `YG_QUANT_END_DATE` | 空库从 `20050101` 到当天 |
| `YG_QUANT_FACTOR_ONLY` | 全部因子 |
| `YG_QUANT_FACTOR_REBUILD` | 增量 |
| `YG_QUANT_FACTOR_WORKERS` | `8` |
| `YG_QUANT_PRICE_ADJUST` | `hfq` |
| `YG_QUANT_BETA_INDEX` | `index_SH000300` |

### 库表

行情底账在 `market_data`；股票日频数值列另发布为 `data/market_projection/` 下的
float64 读取投影，不替代 SQLite。因子在 `data/factors/` 的 bin，不进 SQLite。
其余是行业、股票资料、财务、指数成分等 sidecar。财务截面对齐用 `ann_date`。
