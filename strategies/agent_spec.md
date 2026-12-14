Step frequency: monthly
Length: 120 steps (10 years)


Scoring func (per step): 
MDD_t is the maximum drawtime at time t
MDD_t = max(MDD_{t-1}, 1 - V_t / peak_t)
reward_t = μ_1 · (log ratio of(per-step IRR (of whole portfolio + the new cash that came in) vs (same period performance of the baseline strategy))) -  μ_2 · (MDD_t - MDD_{t-1}) - μ_3 · (trailing 12 month volatility)


State:
Current equity weight of portfolio
trailing 12 month IRR (so IRR assuming a lump inflow of starting portfolio value at beginning of last year+ inflows for the last 12 months) 
Trailing 12 month volatility for each asset
Months since rebalance
Current Portfolio drawdown since last recorded peak

Action:
Since this is a binary portfolio, the agent needs to only suggest a equity weight from [0,1], then bond weight is simply 1 - equity. 
It should also output a binary hold flag, where if hold is true it prevents rebalancing. 
No matter the hold flag, the additional cashflow for the month (the 1000 + any dividends) is allocated to move the portfolio towards the agent's target weights.
if hold is false, the portfolio is rebalanced if it still isn't at the target weights after allocating the cashflow for the month. 
