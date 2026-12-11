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

## Takeaway

The agent's edge over the baseline appears to come from taking on more equity exposure during a rising market, not from skilful rebalancing. These results are preliminary:

* They come from a single training run and a single five-year period.
* The validation period was also used for early stopping and model selection, so this is not a held-out test.
* The period does not show how the agent would behave in a prolonged downturn.
