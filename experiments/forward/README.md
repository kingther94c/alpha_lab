# 前瞻记录

冻结的规则每月底写下目标仓位，之后再用真实价格计分。不下单，不用真钱。由 `scripts/forward.py` 生成，请勿手改。

- 首次记录：2026-12-26
- 价格更新至：2026-12-24
- 已记录的决策月份：1 个

## 成绩（扣成本，相对现金）

| 规则 | 研究结论 | 交易日 | 累计收益 | 比 80/20 | Sharpe | 最大回撤 |
|---|---|---|---|---|---|---|
| 80/20 | 基准 | 0 | – | – | – | – |
| 60/40 | 较稳的备选 | 0 | – | – | – | – |
| combined | 已否决 | 0 | – | – | – | – |
| always held | combined 的对照 | 0 | – | – | – | – |
| 80/20 + half combined | 已否决 | 0 | – | – | – | – |
| industry momentum | 已否决 | 0 | – | – | – | – |

不满一年不显示 Sharpe。几个月的成绩主要是运气：真实 Sharpe 为 0.5 的策略，平均也要约 16 年才能达到 t = 2。

## 最近一次决策（2026-11-30 收盘数据）

| 规则 | 目标仓位 |
|---|---|
| 80/20 | SPY 80%, TLT 20%; 现金 0% |
| 60/40 | SPY 60%, TLT 40%; 现金 0% |
| combined | DBC 9%, XLE 7%; 现金 83% |
| always held | IEF 27%, TLT 14%, SPY 6%, VGK 5%, EWJ 5%, EEM 4%, DBC 4%, GLD 3%, FXI 3%, XLE 3%, COPX 2%, GDX 2%; 现金 23% |
| 80/20 + half combined | SPY 80%, TLT 20%, DBC 5%, XLE 4%; 现金 -8% |
| industry momentum | XLK 12%, IHE 10%, XLE 10%, SLX 8%, SMH 8%, IHF 7%, XOP 7%, OIH 7%, XLV 6%, IBB 6%, XLP 6%, XLB 5%, IYZ 3%, KBE 2%, PEJ 2%, IYT 1%, KIE -0%, GDX -1%, XLI -1%, PBJ -3%, XME -4%, IGV -5%, IYR -5%, XLF -7%, XRT -7%, XHB -8%, PPA -8%, XLU -11%, IHI -11%, IAI -12%, XLY -17%; 现金 100% |

仓位从记录之后的第一个收盘价开始计算，晚记录只会晚开始，不会倒填。现金为负表示借钱加仓；多空组合的现金来自卖空所得。
