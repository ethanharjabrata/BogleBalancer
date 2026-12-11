# Preliminary Seed Convergence Analysis

Models: five PPO runs that differ only in random seed, evaluated over the 2015–2019 validation period.

**In short:** the seeds mostly agree that the allocation should be high in equities, but they do not agree on the details. Seeds 42, 44 and 46 sit near 100% equity, seed 43 is somewhat lower and seed 45 is much lower. The timing of the target drops is different in every run, and no two seeds share a dip.

## Setup

* Seeds 42–46, trained with `n_envs` 16 and every other setting at its value in `strategies/settings.yaml`. Only the seed differs.
* Seed 42 is the reference model from the preliminary results report. The others were trained with the new `--random-seed` flag.
* Validation period: 2015–2019, 60 monthly decisions.

| Seed | Model folder |
| --- | --- |
| 42 | `2026-12-10_17-02-06` |
| 43 | `2026-12-11_20-03-30` |
| 44 | `2026-12-11_21-20-48` |
| 45 | `2026-12-11_21-58-00` |
| 46 | `2026-12-11_22-53-15` |

For each model, the replayed mean target equity weight matches the value recorded at training time.

## Training outcomes

| Seed | Validation score | Episodes | Stop reason |
| --- | ---: | ---: | --- |
| 42 | +0.0556 | 11,008 | early stopping |
| 43 | +0.0342 | 12,800 | early stopping |
| 44 | +0.0451 | 16,400 | early stopping |
| 45 | +0.0075 | 5,008 | early stopping |
| 46 | +0.0503 | 8,608 | early stopping |

The score is the excess terminal value over the baseline. All five beat the baseline, but by very different margins.

## Comparison

Differences are the mean absolute difference from seed 42 across the 60 months, in percentage points.

| Seed | Mean target weight | Rebalance months | Final actual weight | Target diff vs 42 (pp) | Actual diff vs 42 (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 96.4% | 3 | 98.9% | – | – |
| 43 | 93.9% | 1 | 86.6% | 6.7 | 7.8 |
| 44 | 98.9% | 1 | 96.0% | 3.2 | 4.2 |
| 45 | 81.2% | 0 | 80.5% | 16.8 | 18.9 |
| 46 | 98.3% | 1 | 95.1% | 3.2 | 5.6 |

## Plots

![Seed 42 vs seed 43](../visualizations/convergence_analysis/seed42_vs_seed43.png)
![Seed 42 vs seed 44](../visualizations/convergence_analysis/seed42_vs_seed44.png)
![Seed 42 vs seed 45](../visualizations/convergence_analysis/seed42_vs_seed45.png)
![Seed 42 vs seed 46](../visualizations/convergence_analysis/seed42_vs_seed46.png)

## Observations

**Overall allocation.** Four of the five seeds average a target of 94–99% equity. Seeds 44 and 46 are closest to seed 42. Seed 43 is a little lower and seed 45 is the outlier at 81%. Seed 45 never targets 100% in any month, and its target stays between roughly 67% and 91% for the whole period. It also has the lowest validation score and stopped earliest.

**Timing of the target drops.** Seed 42 drops to 56–70% in late 2015, early 2016 and early 2019. The other seeds do not repeat these:

* Seeds 44 and 46 never go below 86%, so they have no comparable dips.
* Seed 43 has its deepest dips (73–75%) in spring 2018 and late 2018 to early 2019. Only the early 2019 dip lines up with seed 42's.
* Seed 45 is lower for most of 2015–2016 and in several 2017–2018 stretches, with a sharp low in early 2019 that does coincide with seed 42's.

The correlation of each seed's monthly target with seed 42's is 0.36 (seed 43), 0.69 (seed 44), 0.40 (seed 45) and 0.78 (seed 46). Seeds 44 and 46 correlate more because they are mostly flat near 100%, not because they dip at the same times.

**Rebalancing.** Every seed chooses to hold in almost every month: 3, 1, 1, 0 and 1 rebalance months for seeds 42–46. They do not agree on which month to rebalance (seed 42: Jan 2015, Jul 2016, Mar 2019; seed 43: Feb 2015; seed 44: Jan 2015; seed 46: Nov 2016). Seeds 43 and 44 rebalance in the first two months of the period, as seed 42 does. With so few events, this is weak evidence either way.

**Actual weight.** Because the agents almost always hold, the actual weight moves much less than the target and depends on the early decisions and on market moves. Final actual weights range from 80.5% to 98.9%.

## Caveat

All models were early stopped and selected on this same validation period, which is a single rising market. Agreement here shows the seeds reach similar behavior on this period, not that the strategy holds up elsewhere. Disagreement between seeds is also not necessarily a flaw in the method: where 100% equity is the best policy, several different targets can produce similar outcomes when the agent rarely sells.
