# Preliminary Training Results

Model: `2026-12-10_17-02-06` (PPO), evaluated over the 2015–2019 validation period.

**In short:** the agent beats the baseline strategy, but it does so mostly by holding stocks, and it does not beat a simple 100% equity portfolio.

## Setup

* Two funds: US equities (VTSMX) and US bonds (VBMFX), with $1,000 contributed every month.
* The baseline is a 75/25 equity/bond portfolio, checked quarterly and rebalanced when it drifts by 5%.
* All strategies share the same 2014 warm-up year, run with the baseline.

## 1. The agent beats the baseline

![Portfolio value of the agent and the baseline, 2015–2019](../visualizations/model_plotting/2026-12-10_17-02-06/portfolio_value_2015-2019.png)

| Strategy | Final portfolio value |
| --- | ---: |
| Agent | $104,069 |
| Baseline | $98,588 |
| **Difference** | **+$5,481 (+5.6%)** |

At the very least, the agent is capable of beating the baseline strategy. The two track each other closely through 2015 and 2016, and the agent pulls ahead from 2017 onwards.

## 2. It does so by rotating into stocks

![Target and actual equity weight of the agent, 2015–2019](../visualizations/model_plotting/2026-12-10_17-02-06/target_equity_weight_2015-2019.png)

The agent achieved this by rotating into 100% stocks, and its target stays there for most of the period.

There are some strange plummets in the target equity weight, down to roughly 56–70% in late 2015, early 2016 and early 2019. These are probably quirks of the RL agent failing to fully converge onto a coherent strategy.

The actual weight moves much less than the target. The agent chose to hold in 57 of the 60 months, so a lower target usually only changed where new cash went, without selling any existing stocks.

## 3. It does not beat 100% equity

![Portfolio value of the agent and a 100% equity strategy, 2015–2019](../visualizations/model_plotting/2026-12-10_17-02-06/agent_vs_all_equity_2015-2019.png)

| Strategy | Final portfolio value |
| --- | ---: |
| 100% equity | $104,806 |
| Agent | $104,069 |
| **Agent shortfall** | **−$737 (−0.7%)** |

The validation years were a bull run, so 100% equity is probably the best strategy available for this period. The agent is unable to beat it. It follows it almost exactly and finishes slightly behind.

## 4. Summary statistics

Computed with `visualizations/model_plotting/2026-12-10_17-02-06/summary_statistics.py` over 2015–2019. The 2014 warm-up is treated as a single lump sum at the end of 2014, followed by the $1,000 monthly contributions. Statistics use monthly data. Contributions are removed from the returns behind volatility, Sharpe ratio and beta. The beta benchmark is the VTSMX total return and the risk-free rate is the VFISX total return.

| Statistic | Agent | Baseline | 100% equity |
| --- | ---: | ---: | ---: |
| Annualized IRR (cash-flow adjusted) | 12.44% | 10.54% | 12.68% |
| Yearly IRR, Q1 | −1.10% | −0.39% | −0.38% |
| Yearly IRR, median | 13.26% | 10.57% | 13.64% |
| Yearly IRR, Q3 | 21.23% | 17.00% | 21.22% |
| Annualized volatility | 12.06% | 9.61% | 12.56% |
| Sharpe ratio | 0.79 | 0.82 | 0.79 |
| Max drawdown | −14.35% | −11.42% | −14.54% |
| Beta | 0.99 | 0.78 | 1.03 |
| Final portfolio value | $104,069 | $98,588 | $104,806 |

The agent only beats the baseline on final value, and on the return that follows from it. On every risk measure the baseline is better:

* Its beta is lower (0.78 vs 0.99), which would help in a downturn.
* Its max drawdown is shallower (−11.42% vs −14.35%).
* Its volatility is lower (9.61% vs 12.06%).
* As a result, its Sharpe ratio is higher (0.82 vs 0.79).

The agent's lead in final value is likely an artifact of a poorly designed reward function that overprioritizes raw price outperformance, rather than risk-adjusted performance.

## Takeaway

The agent's edge over the baseline appears to come from taking on more equity exposure during a rising market, not from skilful rebalancing. It is better only in final value and worse on every risk measure, so we can reject the hypothesis that, in its current form, the RL policy can beat the Boglehead baseline. 

## Caveat 
These results are preliminary:

* They come from a single training run and a single five-year period.
* The validation period was also used for early stopping and model selection, so this is not a held-out test.
* The period does not show how the agent would behave in a prolonged downturn.
