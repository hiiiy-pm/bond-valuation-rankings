# Training time and historical selection in Appendix U

This is a retrospective sensitivity exercise. The local initial design is recorded in Plan.md and Record.json. Followup.md records the date omissions and decomposition after inspecting the training contrasts. These files are internal records and are not an external preregistration. All original test cases recur across specifications. Each test has its own original support. The pooled bill panel includes the 2025 and 2026 development observations.

## Reproduction

Run the parent Run_FRL.py for the full paper. To rerun just Section U in the S2_Replication directory after the Timing and Paired stages, choose a new output directory. For example, use the following command.

```sh
python -B TrainingRun.py --paired ../FRL_results/Paired --cases ../FRL_results/Timing/ClockCases.csv --out ../FRL_training --jobs 3
```

Use one job to reduce memory. Multiple jobs parallelize distinct test years or omission rounds, with one numerical thread per process. The input path called paired must contain the generated features, historical forecasts and cash pairs, not just the small reference tables. The independent price-level route additionally uses PyArrow and the locally held PYield parquet snapshot specified in Daily/Record.json. On this route, run the commands below after TrainingRun.py. They regenerate training aggregates and check the gains without distributing raw indications.

```sh
python -B TrainingSource.py --out ../FRL_training --paired ../FRL_results/Paired --cases ../FRL_results/Timing/ClockCases.csv --source /local/anbima_tpf.parquet
python -B TrainingExtra.py --out ../FRL_training --paired ../FRL_results/Paired --cases ../FRL_results/Timing/ClockCases.csv --source /local/anbima_tpf.parquet
python -B TrainingVerify.py --out ../FRL_training --paired ../FRL_results/Paired --cases ../FRL_results/Timing/ClockCases.csv --source /local/anbima_tpf.parquet
```

TrainingSource and TrainingExtra write TrainingDaily.csv, MixDaily.csv and OmitScores.csv in the output directory. These are the three files in Derived. Offline code verifies cash comparisons against the new fits and then uses the joint aggregates for policy A and paired intervals. It does not reload the original indication series. TrainingVerify recomputes both policy gains via the signed, clipped distance to the quote midpoint. It checks component contributions by enumerating four paths, omission estimates and selected block intervals using DailyStats.simulate. This audit shares the fitted quotes and price source. It does not constitute a new financial sample.

## What changes

- Original uses the archived baseline for the two development panels. Annual applies the same expanding event-time sample to both components. Matched requires historical outcomes priced at the event and at both scheduled origins. Twice duplicates each matched event as a record-count control. Early and Late use one matched row per historical issue-day at 14:45 or 15:15. Both uses the two rows. Schedule admits all priced records at either time. Recent uses the preceding calendar year of priced events. In 2024 Original, Annual and Recent coincide. The common historical sets expand across years.
- The adjusted valuation is the baseline plus the difference between two scenario medians. Both medians use one set of weights for each prediction. At 15:15, TrainingMix.py transfers weights and price scenarios between Matched and Late on coincident training dates and maturities. It reconstructs both original corrections using the full proximity calculation and checks these against the sparse fits. If no large trade is observed the adjustment remains zero. The four orders keep the adjustment components together and put the baseline either first or last.
- The ten consecutive training blocks in TrainingBlocks.py are built separately for each training year with numpy.array_split on ordered active dates. Omit a common block number across included training years. No test date is removed. Original and L are two different evaluation times. The same forests and feature rules are used as in PairFit.price. Omissions vary training data jointly for both components and never change the scoring windows.
- Each time the 15:15 decision is made, own spot records through 15:14:59 are available. Earlier years alone determine fitted parameters. The training outcome uses subsequent trades up to the end of trading. The fixed-window test outcome in T is deliberately held constant across valuations.

## Reference tables in Reported/Training

| File | Interpretation |
| --- | --- |
| Roster | Counts of training rows, unique issue-days, active dates, timing, empty own-spot minute share and median subsequent units. The archived baseline has separate provenance in Paired. |
| Levels | J and A are gains under the two fallback rules. D equals A less J. Positive gains favor the adjustment. |
| Steps | Second fit less first, with the same test records. base and adj denote order-averaged contributions of the baseline and correction. |
| Changes | L less E in J, A and the contrast gamma. Names containing To compare those changes across fits. |
| Components | Baseline, weights and price scenario contributions to the change from Matched to Late at 15:15. Adjustment is the sum of weights and scenarios. |
| Omissions | All ten runs, by calendar year and pooled, on the original test times and at 15:15. The same cases recur. |

Daily and Orig are the original 4,795 bill evaluations, with their own subsequent price windows. Paired has 3,067 common pairs. Eligible has 1,789 pairs valued originally before 14:45. Later has 1,259 pairs valued originally during the reference hour. Another 19 pairs originally valued between 14:45 and 15:00 enter Paired. E and L are test times 14:45 and 15:15. Lo and Hi are pointwise 95% endpoints. Each interval conditions on the training rules, using circular ten-date blocks and 9,999 paired draws with seed 1625. Counts of sign changes in related fits must not be interpreted as probabilities.
