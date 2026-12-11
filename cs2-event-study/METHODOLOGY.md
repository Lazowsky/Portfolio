# Research design and interpretation

## Sources and sample

Transaction-history observations come from the [Steam Community Market](https://steamcommunity.com/market/). PLN prices are converted to USD using [NBP Table A exchange rates](https://api.nbp.pl/). See `src/study_config.csv` for the six event dates, item assignments and comparison roles. The sample is purposive, not a random cross-section of the market.

The export contains 62 unique market series and 66 event–item observations. Each raw JSON contains only `prices`: timestamp, reported median price and recorded volume. Original response metadata and authenticated browser state are excluded.

## Observation counts

The included histories contain 139,464 source records, aggregated into 119,306 daily observations across 62 unique series. Counting available prices within each configured event's [−134,+30] interval gives 10,396 item–date observations (also 10,396 unique item–date pairs in this sample). This excludes a preceding price potentially needed to calculate the first return. Return counts and statistical sample sizes differ from price-observation counts; group tests use item-level CARs, not 10,396 independent observations.

## Preparation and quality checks

The pipeline parses timestamps and numeric values, removes duplicate timestamps, aggregates observations by day, aligns FX rates to the most recent preceding published rate, and checks history coverage and gaps. If several reported medians occur on one day, the daily price is their median; this is not a reconstruction of the median of all underlying individual transactions.

Missing prices are not forward-filled. Returns span observed transactions; the expected drift is adjusted for the elapsed calendar days. Zero volume on a missing day is an analytical convention in the supplementary volume calendar and should not be confused with proof of zero activity where source coverage is incomplete.

## Event study

- Estimation: days −134 to −15.
- Anticipation: −14 to −1.
- Immediate: 0 to +1.
- Main: 0 to +7.
- Persistence: 0 to +30.

Normal log return is estimated from the pre-event history. Abnormal returns are accumulated within each window. One-sample tests assess log CAR against zero; paired tests compare matched series where the design supplies matches. Wilcoxon checks complement t-tests. Statistical significance is interpreted with magnitude, sample size and consistency, not in isolation.

For the thesis presentation, group log CAR is averaged first, then transformed: **100 × (exp(mean log CAR) − 1)**. The pipeline also retains the distinct arithmetic mean of individual percentage CARs. The portfolio adds a clearly named column without changing the existing calculations.

## Limitations

- Small groups reduce statistical power; some exact Wilcoxon tests cannot attain conventional significance with very small samples.
- Multiple events, groups and windows create multiple-testing concerns; nominal p-values are exploratory, not multiplicity-adjusted confirmatory evidence.
- Series may be dependent because they share market conditions. Simple tests do not model all cross-item dependence.
- Steam observations exclude external platforms and private trades; daily data do not establish intraday timing.
- No broad market benchmark is used. Comparisons reduce some ambiguity but do not prove causation.
- Sparse trading, selection criteria, concurrent news and later events affect interpretation.
- CAR is not a realized strategy return: fees, liquidity and execution are not modeled.

## Verification

The portfolio pipeline was run on sanitized cached inputs without network access. All 15 original CSV output tables matched the supplied result tables within numerical tolerance (1e-9). The existing synthetic checks for returns, gap adjustment and percentage conversion passed. This checks reproducibility and selected calculations; it is not an independent validation of all research assumptions or source data.

The offline runner adds an explicitly labelled thesis-metric export while preserving the original numerical outputs.
