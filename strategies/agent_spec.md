Step frequency: monthly
Length: 120 steps (10 years)


Scoring func (per step): 
MDD_t is the maximum drawtime at time t
MDD_t = max(MDD_{t-1}, 1 - V_t / peak_t)
reward_t = (per-step IRR (of whole portfolio + the new cash that came in) term - same period performance of the baseline strategy) -  μ · (MDD_t - MDD_{t-1})


State:
Current equity weight of portfolio
trailing 12 month IRR (so IRR assuming a lump inflow of starting portfolio value at beginning of last year+ inflows for the last 12 months) 
Trailing 3 month volatility
Months since rebalance
Current Portfolio drawdown since last recorded peak

Action:
Since this is a binary portfolio, the agent needs to only suggest a equity weight from [0,1], then bond weight is simply equity - bond. If equity weight is equal to the current equity weight (within 1e-5 because at that point we're looking at a couple cents) the code should specifically choose to not rebalance .

