# 费后主动特异收益研究

## 日度归因与训练标签

股票回测可加 `--specific-report`，Python 使用 `specific_report=True`。Web 在回测参数中勾选「计算费后主动特异贡献」。需要完整的风险因子、申万一级历史及基准成分权重。启用后保留全市场列，即使只交易某个指数池也在全市场估计日度风险模型。建议串行复用 BacktestDataset。启用该选项会增加内存及首次加载时间。

对每个交易日 d，使用 d−1 收盘可见的十个风格、行业和市值权重，对后复权收盘到收盘、昨收到今开收益分别做截面加权回归。仅保存已实现日的残差。隔夜回归只依赖昨收和今开。日内残差等于两次回归的残差之差除以今开与昨收之比，单位为每元开盘资金的贡献。缺价股票不填充收益。风险模型与原收盘持仓归因共享全市场预处理和回归求解器。

- 训练标签在 T+1 开盘进入、T+1+H 开盘退出，算术加总进入日的日内特异收益、中间完整交易日特异收益和退出日隔夜特异收益。缺任一段则剔除。旧版 lgbm_barra 保留 H 日整体回归标签，便于对照。
- specific_holding 用期初持仓相对上期已知基准成分的主动权重乘以收盘到收盘残差。specific_trade 用实际有符号成交股数乘以原始开盘价，除以期初净值，再乘当日日内残差。两者相加得到 specific_gross。
- specific_cost 包含实际佣金、印花税、退市费用及相对原始开盘价的成交滑点。net_specific 将这部分成本全部归给主动选股。净值已含成本，不能再从净值扣一次。未计订单簿冲击和成交容量。
- 缺少有效回归或基准时，毛贡献留空，费用仍全额扣减。检查 specific_valid_rate 与 specific_coverage，后者逐日取组合、基准、成交三项覆盖的最低值。无成交时成交覆盖为 1。未覆盖部分不计入特异贡献。新指标与原版归因树分开展示，不能再将交易收益整体叠加到费后特异贡献上。
- 曲线按每日贡献相加，IR 用日均贡献除以日样本标准差再乘 √252。启动日没有期初组合，不计入统计。active_* 记录模型覆盖范围内实际期初持仓的主动风格暴露。max_industry_deviation 包含参照行业。

## 多头筛选

先用包含完整风格和行业归因的批量评估结果，按交易日划分开发期和验证期。输出目录必须为新目录，避免覆盖之前的研究结果。

```powershell
python -m tools.combo_screen.specific --run data/factor_eval/runs/810c6a4b7829 --split 2024-01-01 --n 50 --period 5 --benchmark index_SH000852 --out data/specific_screen/example_5d
python -m tools.combo_screen.specific --run data/factor_eval/runs/810c6a4b7829 --split 2024-01-01 --period 20 --profile-only --out data/specific_screen/example_profiles
```

1. 仅用开发期评估 residual 序列确定方向，切分前去掉 H+1 行，避免跨期。初筛要求开发期有效日期占比至少 80%、平均归因覆盖至少 90%、逐年同向。原评估的股票池和持有期见 settings.json。变更 period 仅改变成交调仓周期，不改变原始方向估计窗口。
2. 用真实引擎对每个候选分别运行等权 Top N，使用默认交易费率和默认 100 万元资金。信号覆盖至少 85%、有效归因日及平均归因覆盖至少 95%、费后特异 IR 至少 0.8、盈利年份至少 70%、滚动 252 日为正比例至少 65%、成本消耗至多 50%，且 1.5 倍费用、剔除最佳年份后分别仍盈利。通过后再测试最多 5 个等距调仓起点，至少 80% 为正。各起点只做稳健性检查，不作为独立样本。
3. development.csv 保存开发期统计，selected.json 给出有方向的入选名单。仅入选者从验证期重新空仓启动，结果写入 validation.csv。redundancy.csv 给出两两费后贡献相关性、实际持仓和同向交易的 Jaccard 重合率，以及等资金组合相对左侧单因子的 IR 增量。这个增量未考虑合并订单后的成本节约。
4. --profile-only 单独输出 profiles.csv，覆盖所有可确定方向的因子。基于开发期非重叠的日度特异标签，先选股再检查未来覆盖，统计 Top N、前 5%、十档和剔除后 20% 的费前均值。Q10 为高分组。可用来区分排雷、正向选股和双向信号。它不参与自动入选。

## 策略

```powershell
python -m StrategyEngine --mode backtest --strategy lgbm_barra --factor alpha004,alpha040 --label resid --rank-sampling tails --rebalance 5 --retain-rank 100 --specific-report --start 2020-01-01
python -m StrategyEngine --mode backtest --strategy lgbm_specific --factor alpha004,alpha040 --universe zz1000 --n 100 --rebalance 20 --start 2020-01-01
```

示例只展示参数。三个新策略使用 CVXPY 和 CLARABEL，依赖版本见 requirements.txt。它们都自动生成特异报告，需要有历史权重的基准。策略内置风险预算分配器，通用 allocator 参数保持默认。未将任何实验因子写成生产默认值。

- lgbm_barra 新增 --retain-rank，原持仓排名仍在保留范围内时优先续持。--specific-hurdle 大于零时，使用已到期的历史预测估算换仓增益，收益需覆盖预计成本乘门槛，至少积累三组已实现预测后启用。两者默认关闭。启用 --neutral 时最后在平滑后的预测分上中性化。
- specific_ir 按各因子非重叠历史 Top N 袖套的正向费后 IR 加权。估计阶段以目标换仓近似费用，不模拟成交限制。最终组合用真实引擎成交。
- lgbm_specific 预测日度累积特异收益的排序。lgbm_dual 同时按完整有效截面预测落入末档 20% 的概率，扣减标准化概率乘 --downside。主模型默认 tails、uniform、每组最多 512 只、4 线程。
- 三种策略均用历史训练段之后的独立时间段估计分数到收益的斜率，两段间隔 H+1 个交易日。随后使用最近已成熟标签重拟合。校准不足或斜率非正时保留原仓，初始为空仓。校准区间滚动更新，不能当作最终的独立验证期。
- 配置 --n 为持仓上限，默认 100。个股上限取 --max-weight 与 2/n 的较小值。默认风格上限 0.20，市值、非线性市值和流动性 0.15，Beta 0.10。--style-limit 等比例缩放。--industry-limit 默认 0.02。已建仓时 --turn-limit 默认 0.35，按目标权重变动绝对值之和的一半限制。
- 优化器使用模型覆盖的基准成分归一化，最低覆盖 95%。目标函数扣减历史特异二阶矩收缩估计的对角风险、线性交易费用，并奖励保留缓冲区内的旧持仓。--risk-aversion、--cost-penalty、--hold-buffer 可调整。最终换仓比较考虑最低佣金。只在风险合规时允许因预计增益不足而持有。
- 在较宽候选集合上求解，按行业最低需求与权重缩减至 n 后再次求解。该近似算法可能错过可行组合。求解失败、候选不足或覆盖过低，保留原持股并在 skips 记录原因。约束只作用于新目标，持股漂移、停牌、涨跌停、整手取整、跳过调仓均可能让实仓偏离。请同时检查每日暴露和跳过调仓记录。
