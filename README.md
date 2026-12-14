# BogleBalancer
A test to see if Reinforcement Learning techniques can be used to assist in portfolio rebalancing for Boglehead investors.

## Overview
BogleBalancer explores whether modern Deep Reinforcement Learning (DRL) can enhance classic passive portfolio management without abandoning low-cost, long-term index investing principles. While conventional Boglehead rebalancing relies on static calendar schedules or rigid percentage thresholds, this project evaluates if an RL agent can learn intelligent, tax-aware rebalancing of a two-fund portfolio (US equities and US bonds).

## Research Objectives
This project evaluates the viability of DRL agents in portfolio management by testing four primary hypotheses:

1. **Policy Stability & Convergence:** Does the agent converge on a consistent, stable policy regardless of training data bootstrap techniques, historical data sampling, or seed initialization?
2. **Black Swan Resilience:** Does the policy resist catastrophic collapse during extreme tail-risk events? *(Note: While stress-tested against severe historical and synthetic market shocks, the framework acknowledges that true black swan risks remain inherently unquantifiable).*
3. **Friction & Tax Awareness:** Can the reward structure force the model to account for real-world tax drag, including short/long-term capital gains tax and dividend tax?
4. **Tactical Contrarian Tilt:** Can the agent leverage market signals to make disciplined, minor contrarian rebalancing adjustments (buying deep dips, taking minor profits in hyper-extended regimes) without drifting into active trading?

### Stretch Goal: Optimal Glidepath Discovery
Can the agent autonomously determine optimal portfolio weights and dynamically shift asset allocation relative to time remaining until retirement?

This is not a current objective, as there is no contiguous 40-year timeframe of held-out testing data to evaluate it on. It remains an extreme stretch goal for when I figure out a way to model a bond fund's performance that mimics something like VBMFX.

## Latest Report
See [reports/preliminary_results.md](reports/preliminary_results.md) for the latest results.

## Model Specification
Each episode is 120 monthly steps (10 years), with a new cash contribution every month.

### State Space ($S_t$)
* Current equity weight of the portfolio
* Trailing 12-month IRR, treating the portfolio value at the start of the window as a lump inflow, plus the inflows over the following 12 months
* Trailing 12-month volatility of each asset (equities and bonds)
* Months since the last rebalance
* Current portfolio drawdown from the last recorded peak

### Action Space ($A_t$)
* **Target equity weight** in $[0, 1]$. The bond weight is 1 minus the equity weight.
* **Hold flag** (binary).

The month's cash flow (the contribution plus any dividends) is always allocated to move the portfolio towards the target weights. If the hold flag is false and the portfolio still isn't at the target weights after that, it is rebalanced. If the hold flag is true, no rebalancing takes place.

### Reward Function ($R_t$)
The agent is rewarded for beating the baseline strategy and penalized for deepening its maximum drawdown:

$$R_t = \log\left(\frac{1 + IRR^{portfolio}_t}{1 + IRR^{baseline}_t}\right) - \mu \cdot (MDD_t - MDD_{t-1})$$

$$MDD_t = \max\left(MDD_{t-1},\ 1 - \frac{V_t}{peak_t}\right)$$

* $IRR_t$ is the single-month return of the whole portfolio, including the new cash that came in.
* $IRR^{baseline}_t$ is the performance of the baseline strategy over the same month.
* $MDD_t$ is the maximum drawdown up to time $t$, where $V_t$ is the portfolio value and $peak_t$ its running peak.
* $\mu$ is the weight of the drawdown penalty.
## Test Year Backtests to date
**0**

*The above number is a tally to track how many times I have evaluated the RL agent's performance on my truly held out test years from 2020-2025. As this number increases the greater the risk of the test summary statistics becoming an overconfident evaluation of the model under genuine inference conditions*
## Disclaimer
*This repository is strictly for academic research and experimental simulation. It does not constitute financial advice. Machine learning models trained on historical financial data can overfit, fail on out-of-distribution events, and generate unintended trading behaviors.*
