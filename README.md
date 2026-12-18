# Replication for When do fallback prices reverse bond valuation rankings?

Supplement S2 • Finance Research Letters

The primary comparison uses the same quotes, issue-days, date weights and absolute loss when the fallback price changes. The main comparison retains every priced issue-day. Alternative weights, samples and comparison pairs are explicitly labelled in the sensitivity checks.

See the [reference-hour study](Timing/README.md) for the Section S checks on registration times, the two supplemental fits, paired intervals, coverage, two-sided interpolation and a constant-spread rate adjustment.

The [paired revaluation study](Paired/README.md) documents Section T, the common-window results in Table 2C, the archived development estimator and alternative fits. Both standard runs include this stage.

The [training study](TrainingChecks/README.md) covers Section U, including matched histories, changes in valuation time, the correction components and the ten training block omissions. Both standard runs include these refits. The entries for all nine designs refer to the nine full training specifications, before block omissions.

## File layout

All supplied extracts, intermediate summaries and model arrays are unpacked. Use the folder as supplied, with no preparation step. DataFiles.json lists the SHA-256 digest of each expanded file. Run_FRL.py verifies the file inventory before starting. Original study records preserve the original download and package hashes. The optional source checks may require separately downloaded third-party files in their native formats.

## Running the analysis

Run the commands from the directory containing Run_FRL.py (the repository root or the S2_Replication folder in the supplement). Use Python 3.12 with the versions in requirements.txt. The tested interpreter was Python 3.12.10. Once dependencies are installed the scripts work offline.

```sh
python -m pip install -r requirements.txt
python -B Run_FRL.py --out ../FRL_results
```

For the shorter route starting with archived quotes, use a separate output directory.

```sh
python -B Run_FRL.py --quick --out ../FRL_quick
```

The full route runs Replicate.py with --skip-figures and reads the fitted Base/*_Prices.csv files. Development retains its original baseline. The short route skips base fitting, except for the outlier exercise. Both routes refit the historical comparisons. Both routes verify the main results, run the date, floor and extreme-price calculations, and generate the six final vector figures. Choose a fresh directory outside this package. Do not disable Python assertions. Floating-point differences and changes in tree implementations may produce small discrepancies. Diagnostics from the base stage use more samples and models than the main article. Their identifiers are kept for auditability.

## Figures in the article and online appendix

The standard routes write six vector PDFs in Figures/. Result paths in the table below are relative to the output directory. The reference results are in Reported/. The following command rebuilds just the figures using the shipped tables, without fitting models or downloading any files.

```sh
python -B PublicationFigures.py --out ../FRL_art
```

To use a completed run, append `--results ../FRL_results`. Daily/Summaries/ByDate.csv supplies date-level inputs for the paired bootstrap. All graphics are computed from data. OpenAI Codex assisted with programming and visualization.

| Output | Data and interpretation |
| --- | --- |
| Fig1.pdf | Daily/Blocks.csv and the supplied Daily/Summaries/ByDate.csv. Paired 2024 and pooled gains, descriptive density contours and pointwise 95% intervals for both gains and their difference. |
| Fig2.pdf | Daily/PricePath.csv and Paths.csv. Grid paths and exact thresholds, with annual and pooled winners. |
| Fig3.pdf | Training/Levels.csv and Training/Steps.csv. Nine designs on three overlapping samples. Original, Annual and Previous year coincide in 2024. Both uses matched historical issue-days at both scheduled times. The lower panels show the change in A from Original to Schedule (All scheduled). |
| Omission.pdf | Figure O.1 from FRL/path.csv. The shipped reference copy is Reported/path.csv. |
| Floors.pdf | Figure R.1 from History/Paths.csv, Crossings.csv and Floors.csv. |
| Bounds.pdf | Figure R.2 from Institution/Radii.csv and Bounds.csv. |

## Daily indicative prices and article map

The daily extension matches same-day, same-maturity Brazilian Treasury bills (LTN, Selic 100000) and fixed-coupon bonds (NTN-F, 950199) to ANBIMA indicative unit prices. These are ex post evaluation targets. The forecast models receive no such input. The archived six panels have 7,243 distinct observations. DailyPanel.py adds 1,086 coupon cases in 2025 by refitting the 2024 historical sample. These observations also supplied training examples for 2026 and do not constitute an independent validation market. The 663 original bills and the earlier coupon fit are not added twice.

- Both routes run DailyPanel.py, DailyStats.py, FailureGroups.py and WindowSelection.py. PublicationFigures.py runs after the training checks. Section G retains the six original panels for the month-end exercise. Sections D and E include the daily extension. Estimates are compared with Reported/Daily after calculation.
- The ordinary offline route uses the derived comparisons in Daily/Summaries. It verifies calendar coverage, issue counts, the original scores from rebuilt predictions, both attribution identities and the endpoint signs. It recalculates paired intervals, annual means, date omissions, weighted results, window summaries and the two daily figures. The maturity omissions, price paths, mark agreement and policy grid require restricted-source inputs to recompute from scratch. The offline route checks and exports the corresponding derived tables. The full historical PU database, individual fund positions and intraday DI1 data are excluded. A code license is not a data license.
- Source credit goes to [ANBIMA](https://www.anbima.com.br/pt_br/informar/ferramenta/precos-e-indices/taxas-titulos-publicos.htm). We used the [PYield Data archive](https://github.com/crdcj/pyield-data), [release dated December 18, 2026](https://github.com/crdcj/pyield-data/releases/tag/data-2026-12-18). The file is anbima_tpf.parquet. See Daily/Record.json for its checksum and retrieval time. The snapshot covers January 2, 2020 through December 17, 2026. For 29,510 issues by date of these two types, the price recovered from the reported rate is within 0.000001 BRL. The five 2026 bulletins match all 85 corresponding unit prices. This audits consistency and a subset of historical transcription. Historical errors, revisions or delays remain possible. Users should verify source terms and accuracy for their own use.
- BCB public registration archives are used under the database terms below. History/NTNF_2025 holds public daily originals and operations for the supplementary year. Daily/Session contains 439 BCB daily files to fill session totals for development bills and 2026 coupons. The respective internal ledgers contain source URLs and checksums. The other panels obtain session totals from the original archives. Neither the post-origin gate nor switching sources is prescribed by ANBIMA.
- Daily/Plan.md is a local record. It follows previous market work, initial source inspection and the old five-day results. Common price paths, the cutoff grid, common-date, time-window, volume-weight and maturity controls are additional exploratory analyses.

### Optional direct verification

With lawful access to the exact source snapshot, run the following commands from the same directory after completing the offline route. Python 3.12 with pyarrow 17.0.0 was used to read the parquet input. Leave out --official if five raw bulletins are unavailable. No download or token is needed by the default route.

```sh
python -B DailySource.py --cases ../FRL_results/Institution/Cases.csv --extra ../FRL_results/Daily/Supplement.csv --source ../source/anbima_tpf.parquet --official ../bulletins --output ../reconstructed
python -B DailyStats.py --cases ../FRL_results/Institution/Cases.csv --extra ../FRL_results/Daily/Supplement.csv --summaries ../reconstructed --out ../reestimated
python -B FailureGroups.py --summaries ../reconstructed --out ../reestimated
python -B WindowSelection.py --summaries ../reconstructed --out ../reestimated
python -B CheckSelection.py --cases ../FRL_results/Institution/Cases.csv --extra ../FRL_results/Daily/Supplement.csv --source ../source/anbima_tpf.parquet --official ../bulletins
```

The first command checks all issuer and date keys, reprices both bond types, verifies the original overlaps, recomputes the loss differences, exact roots, clock and quantity restrictions, and writes derived data to a fresh directory. Compare those ten CSV files with Daily/Summaries. The release identifier is fixed because the project updates its archive.

| Location | Output under Daily | Meaning |
| --- | --- | --- |
| Table 1 and Fig. 1 | Comparisons.csv, Blocks.csv | Use spec=all and block=10. gj restores VWAP. gc replaces only new failures. ga replaces all. shift is ga minus gj. new and old partition shift. gh uses the daily mark everywhere. va is the baseline MAE against the mixed target. Each issue-day carries the same weight within a day. Dates carry equal weight. |
| Table 2 and Fig. 2 | Weights.csv, FailureGroups.csv, Paths.csv, PricePath.csv | g0 uses all eligible later prints. session, priced and gn test all reported, priced unflagged and later unflagged activity with no recurring-price filter. scope=all or new moves failure prices towards the observed mark. Knots are solved before creating a grid for plotting. FailureGroups separates disjoint failures due to the session, restricted records, post-valuation clock and recurrence screen. This additional decomposition was calculated after inspecting the daily estimates. The four components are order-specific. |
| Table 2B, S1 E.3–E.5 | WindowSelection.csv, MatchedDates.csv | The timing and instrument comparisons are exploratory. The first file reports within-instrument changes. The second pairs changes on common dates. Use block=10 for the article. |
| S1 D and E | Precision.csv, Overlap.csv, Timing.csv, OmitSummary.csv, LeaveDate.csv, Cutoffs.csv, HalfYears.csv, Channels.csv | Omit dates or maturities without retraining. Intervals with pair or four prefixes are Bonferroni percentile limits for two or four scores. Blocks are drawn from active dates. stratified preserves the number of dates in each calendar year. outside_collation removes both five bulletin days and CVM matches. |
| Additional 2025 coupons | Reconcile25.csv, Coupons25_Quotes.csv, Coupons25_Valuations.csv, Supplement.csv | 2024 fit on 1,267 labels, 1,134 forecast decisions, 1,086 subsequent VWAPs. Prices expressed relative to c are in BRL per 1,000 securities. |

### Reading the additional comparisons

- WindowSelection.py uses the daily panel with spec=all. On each date, the issues passing the full-session priced and unflagged test make up the eligible pool. The shorter window adds a fixed number of failures from this pool. The exact average over all subsets of this size equals (gh minus priced) times added divided by eligible. Empty pools contribute zero. The denominator in both daily means is the full number of priced cases. The only randomness in the reported intervals is circular resampling of active dates.
- The columns represented by measure in WindowSelection.csv include clock (gn minus priced), expected (uniform selection at the same frequency), sorting (clock minus expected), uniform_gain (priced plus expected) and volume_gap (volume-weighted change minus equal-issue change). The field choice counts dates with multiple possible subsets. The total change due to introducing the screen when using indicative fallback is screen_total, which equals screen_pass plus screen_new on every date.
- CheckSelection.py optionally verifies the uniform benchmark and the selection component directly from the price file, using the portion of each price move inside the two valuations. It checks every date and panel against the shipped daily summaries. It does not export individual prices. For common dates, gap_change is the bill shift less the coupon shift. gap_volume_change uses quantity weights within date. The same resampled dates apply to both assets. Neither this comparison nor the selection exercise was prespecified in Daily/Plan.md.
- The 122 reference tables include 20 daily, eight timing, five paired and six training outputs. Some offline outputs are verified exports of stored aggregates, including the path and price-source checks. Source-level reconstruction and offline replication answer separate questions.

## Earlier institutional comparisons in S1


This version separates a documented eligibility threshold from a hypothetical price rule. We count reported spot registrations, using separate full-session and post-valuation windows. Application to post-valuation prices, restoring a VWAP, an alternative closing mark and all sensitivity sets are research choices. No ANBIMA contributor assessments, FBIL curve or regulated closing prices are reproduced. All tests use known historical dates.

Both full and quick modes run the extension. The source of the institutional results is Reported/Institution, compared after estimation and never read for model fitting. The build checks all 24 extension CSV files. Input checksums and the local sequence are in Institution/Record.json and Institution/Plan.md. A local record is not independent preregistration.

| Paper | Files under the output directory | Use |
| --- | --- | --- |
| S1 C and F | Institution/Joint.csv, Selection.csv, Absolute.csv, Steps.csv, Paired.csv | g0 is the original gain, gf the filtered gain with empty-group protection, g10 the 10% fallback and gj the joint numerical test with VWAP restoration. initial and passed count eligible issue-days before and after the filter. lost counts the difference. min units in Steps is an integer lower bound inclusive. |
| S1 F.3 and Fig. R.2 | Institution/Bounds.csv, BoundsGrid.csv, Radii.csv | crossing means only initially eligible, newly deficient observations. any_failure allows separate price choices on all failures. critical_bp is the infimum distance in units of previous-price DV01. An empty field means that the opposite winner is impossible. The diagram samples the exact bounds for display only. |
| S1 C and F | Institution/Decomposition.csv, CommonCI.csv, TimeWeights.csv, Omissions.csv, Clock.csv, WindowCI.csv | Report case-mix changes on the same dates before and after the filter. Clock uses only a transferred window rule. The earlier comparison is a Brazilian local-clock exercise. |
| S1 G | Institution/Alternatives.csv, CVM.csv, CVM_dates.csv, MarkChecks.csv and MonthBlocks.csv | applied uses a mark for every failure. cross_only replaces only newly short cases. regular and issue-day averages answer different questions. The 2024 session check keeps the unfiltered target on passing dates and uses the all-day counts. MonthBlocks uses matched observations in date order, including gaps. |
| Underlying observations | Institution/Inputs.csv, Cases.csv | Prices in V,F,raw,A,B and fallback are centered at c and multiplied by 1,000. Recover unit price as c + stored price/1,000. CVM prices use raw BRL per security. All main results give equal weight to each date. The original subset is contained in AllBills24. |

### Sources and optional reconstruction

- [ANBIMA November 2023, sections 5 and 9](https://data-strapi.prd.anbima.com.br/uploads/Metodologias_ANBIMA_de_Precificacao_Titulos_Publicos_VF_7d2a9bb200.pdf) and [Financial Benchmarks India, August 8, 2024, sections II and VI](https://www.fbil.org.in/uploads/FBIL_Revised_G_Sec_Valuation_Methodology_Finaldocx_de34c9b72e.pdf). Record.json lists the actual PDF digests. 
- The new fund inputs are derived from the [CVM public portfolio database](https://dados.cvm.gov.br/dataset/fi-doc-cda), under the Open Data Commons Open Database License v1.0. Attribution to Comissão de Valores Mobiliários applies to the fund aggregates. See ODbL-1.0.txt. CVM_Marks.py can recreate the eligible mark summaries with the 41 monthly files in Institution/CVM_sources.csv. Put the named CSV members or their public ZIP archives in a separate source folder. Run python -B CVM_Marks.py --source ../CVM --out ../rebuilt_marks. Use the uncompressed member hashes to distinguish subsequent CVM revisions. No individual fund IDs or positions are supplied in this package. Only issue-date aggregates with at least three reporting entities are included.
- ANBIMA unit prices are separate. Only five dates of aggregated model and benchmark differences are included in Institution/ANBIMA_day.csv. Both samples overlap. ANBIMA_Check.py verifies the input digests in Institution/ANBIMA_sources.json and reconstructs these day scores given the corresponding lawfully held text or gzip files. After the main run, use python -B ANBIMA_Check.py --source ../ANBIMA --cases ../FRL_results/Institution/Cases.csv --output ../recomputed_days.csv. The default run verifies results from the stored day scores. It does not retrieve vendor marks.
- The previous ANBIMA_Daily.csv and CVM_Daily.csv under Data use earlier model definitions or different panels. Their legacy external comparison is distinct from the two fixed quotes in this extension. Prior archive records were reused. The inclusion of these comparisons is retrospective, including the decomposition, checks of calendar cutoffs, DV01 stresses, substitution at observed marks and the small-sample intervals. 

### End checks

InstitutionAudit.py independently verifies the sign to either side of each finite tolerance in CheckLimits.csv. ClockCutoffs.csv reports exploratory local-minute restrictions (1020, 1065, 1095, 1440). The 17:00 restriction is a forecast checkpoint and 18:15 is the contribution time in the November 2023 ANBIMA manual, not an assertion about actual publication. The two middle settings yield the same available bill sample. Complete.csv retains observations with no suppressed prices in either unflagged window.

## Detailed map of the historical experiments

| Location | Files relative to the output directory | Interpretation |
| --- | --- | --- |
| Original panel coverage, Fig. R.1 and S1 J | History/Summary.csv, Paths.csv, Crossings.csv, Floors.csv | One row per panel in Summary. Paths contains all knots. Floor 0 filters wherever possible, floor 1 restores the original. A fallback threshold belongs to the interval on its left. Partial roots are ties. |
| S1 K.2 | History/Checks.csv, BlendProfiles.csv, BlendStats.csv | Date versus issue-day weights. BlendStats gives the nonreversal interval, cutoff at 10%, paired contrasts and cover over both rules. Nonreversal bounds are blank when endpoints do not share a sign. |
| S1 J–K | History/Pooling.csv, Intervals.csv, OmitDate.csv, LeaveDayPaths.csv, Checks.csv | Daily membership decomposition, paired date blocks, omissions and alternative size cutoffs. OmitDate gives three selected prices. LeaveDayPaths checks every floor. |
| S1 J | History/Reconcile23.csv, Reconcile24.csv, *_Quotes.csv and *_Valuations.csv | Records by issue, date and segment. Quotes are written before adding the later price and disclosure fields. Training dates precede evaluation. |
| S1 K.4 | History/Rotation.csv and RotationCases.csv | Analytical average over equal-volume control positions. One row per outcome, weight and block length in Rotation. Use metric date and block 10 for Table K.2. |
| S1 H–I | FRL/retention_*.csv | Original panels, full proportional discount, alternative quotes and model checks. |
| S1 L–O | FRL/summary.csv, tickets.csv, joint.csv, date_controls.csv, path.csv, outlier_joint.csv | Select cap 50 once per panel and margin. The curve of adverse leads for original, half and free is Figure O.1. Here the lead is oriented toward the original winner. |

## What changed in the historical analysis

The procedure is chronological within each test but the work is retrospective. Code and tables for the original panels remain available. The tests on new coupon registrations used a dated local plan in History/Protocol.md. PlanLock.json identifies the original files by hash and project-relative path. The timestamp is local evidence, without independent registration. Reuse.md and ReuseLock.json describe the additional reuse of archived inputs. The blend thresholds and Rotation.py are exploratory extensions following inspection of results.

- See the [BCB service documentation](https://olinda.bcb.gov.br/olinda/servico/negocios_registrados_selic2/versao/v1/documentacao). The daily list and transaction coverage needed for this design starts in January 2023. History/availability.jsonl records selected probes. Historical aggregates lacking the registration clock cannot substitute for operation files.
- History/NTNF_2023 and NTNF_2024 contain 492 daily bulletins and 2,651 previously unused coupon operation files with 201,549 registrations. Each internal files.csv gives paths, source URLs and SHA-256 digests. The raw database is attributed to Banco Central do Brasil. ODbL-1.0.txt accompanies the Selic data and extracts. History/jobs.csv and downloads.jsonl trace the new requests, including retries. The ten previously inspected dates in 2024 are excluded even as lagged inputs. The coverage check reconciles the two segments of every file. Daily lists, earlier bill histories and common economic events were known.
- HistoryInputs.py builds rosters, valuation times, lagged quantities, cash flows and price histories from the supplied records. LTN_Roster, LTN_Contracts, LTN_Register and LTN_Sources document bill context and provenance in plain CSV files. The combined 2024 bill panel reuses these data. It cannot count as fresh validation. The legacy bill fit uses the saved 2023 training inputs.
- HistoryTest.py fits only on preceding observations. Coupons24 is the primary new test with all of 2023 for training. Coupons23H2 uses the first half of 2023. Its outcomes enter training for Coupons24. Fixed24 holds the first-half fit and uses exactly the same 2024 comparisons. Extension24 is the original 663-observation panel. Other24 is its 1,400-observation complement in AllBills24. Development25 and Development26 split the development sample. Coupons26 is the original 2026 coupon sample. Do not sum overlapping rows.
- Positive gains mean smaller absolute error for f in BRL per 1,000. The original bill reversal disappears over the combined sample with equal date weights and returns under equal issue-day weights. No floor reverses either policy for Coupons24. The earlier coupon panel changes winner in the opposite direction. A *_matched flag requires both endpoints to favor the same model and some interior floor to favor its rival. A *_flip flag alone does not. The tolerance is 1e-8 on the aggregate gain and 1e-6 on individual switches in Floors.csv. A negative any_restoration_lead describes discretionary filtering by issue-day.
- Aggregation.py evaluates the fixed-profile mixtures and paired weight gaps. Rotation.py integrates the absolute loss differences under a circular, equal-volume control on the filed trade sequence. None of these operations retrains a model in response to a ranking change. Conditional intervals exclude fitting and specification uncertainty.

## Original estimation and checks

| Location | Files | Interpretation |
| --- | --- | --- |
| A and B | Base/*_Prices.csv, Base/Ranking_Counts.csv | Count decision keys, valued outcomes, dates and maturities. Historical donor construction is in price_model.py and quoter.py. |
| Appendix M | Base/Coupon_Example.csv, Coupon_Subsets.csv, Grouping_Counts.csv and Price_Coverage.csv | Use the 256 subsets of March 5, the price_second bundle rule and coverage subset both. |
| Appendix N | FRL/joint.csv, outlier_joint.csv and Base/Extreme_Prices.csv | Half_div permits fractional volume. Retain requires a surviving recurring record if one exists. |
| Appendix P | Base/Block_Contrasts.csv | Use tau 50, subset mixed and block 10 or 20. The equal-volume control integrates over the volume axis. |
| Appendix Q | Base/Coupon_Evaluation.csv and Coupon_Mechanism.csv | Use sample all and block 10. The split comparison uses folded as the comparator in Mechanism. |

## What the new tests compute

- Retention.py reconstructs pre-valuation large prices from the stored cash records. It checks total priced quantity, the recurring share and the VWAP against the model archive. It evaluates all residual shares and every admissible crossing with either fixed mark. At a boundary the fallback rule still uses the filtered price. Immediately above it the original average returns. The partial curve interpolates in reciprocal floor. Each segment is checked at its harmonic midpoint by date, with direct retained-quantity calculations at eight additional reporting values. The end observations with only one group always use their original price. The largest allowed volume challenge is a separate question from the common policy.
- Columns gate and gate10 refer to fallback, partial and partial10 to proportional restoration, and full to removal with the empty-group convention. In retention_cases, hshare is the share left after complete removal. Volume weighting uses original post-valuation quantity. The primary results give dates equal weight and issues equal weight within date. A row of retention_checks that changes the averaging weights reports just the four selected comparisons. Empty entries for other statistics in those rows are intentional.
- Retention_intervals uses 9,999 paired circular draws per block length from stats.py with seed 1625. Uniform_level and uniform_change are the common half-widths across both rules and all floors at block length ten, computed separately in each sample. Pointwise rows have percentile endpoints. Simultaneous rows have only a half-width. Neither analysis includes model estimation, panel selection or the choice of rules in its uncertainty measure.
- Use Reported for selected numerical checks, including Reported/Base for the original estimation stage. They are validation targets. The full analysis does not optimize on the reference tables.

## Reading the experiment files

- Development is the 2025–26 bill sample, Transfer is the original historical 2024 bill subset and Coupon covers the first half of 2026. Edge and ancillary files preserve additional diagnostics. They do not enter the main panels. The panel identifiers are stable across the two code stages.
- In the final *_Prices.csv files market is the baseline v, prior is the adjusted price f from (B.2), prelim is the initial price b and complex is the calibrated q from (P.1). The earlier *_Results.csv files use complex for f. Historical comments in base scripts refer to these three procedures as (5), (6) and (7) for f, q and the share shift, respectively. Use the notation and numbering of S1 for the article.
- FRL.py reconstructs eligibility from the cash records. The comparison uses exact integer arithmetic for the score after converting the stored floating-point quotes to their rational representations. A small numerical tolerance in normalized prices keeps boundary ties from being counted. For up to 12 positive records the whole-record routines also check every subset. The date envelopes use the value bounds in MeanRanges.py.
- In tickets.csv, tau is the required lead in reais per 1,000, R is the recurring quantity in securities, k is the minimum count, greedy is volume in the first sorted crossing, lex minimizes volume among minimum-count crossings and best minimizes volume without a count restriction. Only feasible crossings are listed. In the price matrices R denotes a share. In summary.csv, different and different_lex contrast greedy or lex against best before imposing a volume cap. These columns and the unconstrained counts repeat across caps. Sum only one cap row per panel and margin.
- In joint.csv, at_k and at_k_minus_1 report gains in the original orientation, positive in favor of f. A missing predecessor at k=0 is intentional. Dates in deleted give one minimizing set. The lower and upper endpoints are attainable separately. They need not be joined by feasible intermediate gains. A day retained in the analysis always keeps its original issue weights. No missing-date calculation re-estimates the models.
- DateControls.py enumerates non-wrapping consecutive runs and draws 100,000 uniform subsets per panel, using the same draws for each rule. Each draw omits the integer part of a tenth of active dates. The three seeds are 20261218 through 20261220. Each panel uses an independent generator. The two types of omission and the block bootstrap in stats.py answer different questions. The interval calculation uses 9,999 circular resamples with seed 1625.
- ExtremeControls.py preserves the origin features and removes post-origin coupon reports above ten times the previous contract price. The outcome_only run holds both comparison forecasts fixed. The reestimated run fits the models on the revised training outcomes. OpenAI Codex assisted in programming and visualization.
- The base entry point Replicate.py is called with --skip-figures. It also retains ancillary tests for maturity, exposure, outside benchmarks and conditional information. Running it alone does not reproduce the FRL comparisons. The extra diagnostics use distinct subsets, some with hindsight information, and do not enlarge the validation sample.

## Input dictionary

All inputs in [Data](Data) are plain CSV. A row key is date `u`, checkpoint minute `h` and maturity `m`. The registered decision minute `tm` determines which unflagged spot records are available. One key is selected per issue-day. Minutes and seconds count from midnight local time. `K` counts business days to maturity. `c` is the previous contract average in BRL per bill. `dv` is the inherited scale in Appendix B. For any normalized price `z`, the corresponding price per bill is `c + dv*z/1000`. Relative adjustments in the input development matrix use the market mark as zero. All forecast columns in the replay outputs use the previous contract average as zero.

| File group | Contents and use |
| --- | --- |
| Training | 2023 expanded training observations and the original training panels for 2024 and 2025. The two panels labeled train24 and train25 are distinct from the 2024 transfer file. |
| Development | Origin covariates and archived baseline estimates for 2,948 previously examined decisions. `candidate` is the earlier allocation policy, `active` flags eligible DI1 comparisons and `q_mix` is the archived adjustment for that benchmark. |
| Transfer | 744 origins. `both_new` indicates two previously uncollected registration files. `prior_seen` records the status of the prior file. The baseline algorithm is fitted afresh using only 2023. |
| Cash | Selected BCB registration fields. `ticks` is the reported price times 100,000,000 and `qty` is the number of bills. `part=N` denotes unflagged spot records. Transfer also includes flagged settlements F for a control, plus the rate in 0.0001 percentage points and the reported amount in cents. Only priced N enters the outcome. |
| Disclosure | Counts and quantities of unpriced N registrations in the 744 transfer decisions. The pre window includes the decision minute, the post window starts after it. These auxiliary counts are never imputed into measured volume or used as features. |
| Reference | Frozen forecasts and selected checks for the two panels. Run reads these only after constructing forecasts and outcomes. |
| FundScores and FundPairs | Previously reviewed 2024 CVM month-end valuations summarized by date, including matched quotes evaluated against two different targets. |
| ReferenceMarks | Daily summaries of 2026 CVM fund valuations and ANBIMA reference comparisons. |
| [Coupon_Disclosure](Data/Coupon_Disclosure.csv) | The same fields as [Disclosure](Data/Disclosure.csv) for 674 coupon decisions. For each key, count N records with withheld prices and sum their quantities separately through the valuation minute and strictly after it, using the BCB Selic operation files. Zero counts indicate complete prices in the observed files. No suppressed values are inferred. |
| CouponTraining and Coupon | 2025 NTN-F covariates and January–June 2026 test inputs. Associated Cash files retain priced N registrations on decision keys. There are 1,134 training decisions and 674 test decisions. |
| Edge and Edge_Keys | July through December 16 feedback history of 619 decisions and the 106 previously unopened current issue-day keys. Only 101 of these keys yielded decisions. The remaining history serves the local estimators. |
| Calibration | Recorded reference quotes and outcomes, checked after fitting. The Edge reference includes the two formal endpoint solutions. |
| CVM_Daily and ANBIMA_Daily | Date-level loss and count aggregates used for ancillary checks. The ANBIMA time windows overlap. |

The 101 origin fields from `quick` through `amount` cover curve, maturity, price, volume and timing information. The 21 fields from `history` through `pastrecords20` summarize earlier activity. Their field selections and transformations appear in [price_model.py](price_model.py). The selected records are sufficient to reproduce the article from the archived decision matrices. They do not reconstruct the universe of all public debt operations. Do not concatenate training and evaluation panels to make an enlarged test. Previously evaluated 2025 observations may be used in training for 2026, and newly obtained prior files can also be current files on another date.

## Provenance and scope

The principal source is the [Banco Central do Brasil Selic operation archive](https://dadosabertos.bcb.gov.br/dataset/negocios-registrados-selic). The [BCB secondary-market archive](https://dadosabertos.bcb.gov.br/dataset/negociacao-de-titulos-federais-no-mercado-secundario) supplies earlier issue membership. [Selic disclosure notes](https://www3.bcb.gov.br/novoselic/informacao-precos-negociacao.jsp) describe exclusions. The additional valuation checks use [CVM portfolio reports](https://dados.cvm.gov.br/dataset/fi-doc-cda) and [ANBIMA references](https://developers.anbima.com.br/pt/documentacao/precos-indices/apis-de-precos/titulos-publicos/). Both BCB databases and the CVM portfolio database are available under the [Open Data Commons Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/). The selected Selic records in the `*_Cash.csv` files are extracts from the BCB database. The guide describes the selection, time fields and price scaling. The source database license applies to these extracts. The package releases daily error summaries without identifiable holdings. Raw DI1 bars, the full vendor price series and individual portfolios are outside this package. Independent verification of the archived references requires their original sources.

Instrument terms are documented in the [Brazilian Treasury notice of August 26, 2021](https://cdn.tesouro.gov.br/sistemas-internos/apex/producao/sistemas/thot/arquivos/publicacoes/41317_1314257/Portaria1015NTNF.pdf?v=8501) and the [ANBIMA cash-flow example](https://www.anbima.com.br/data/files/5A/E2/F9/E9/012D7510E7FCF875262C16A8/Deliberacao_n19_1_.pdf). For coupon bonds `dv` is based on the previous business day's dirty-price derivative. Bill and bond exposures use different cash-flow schedules.
