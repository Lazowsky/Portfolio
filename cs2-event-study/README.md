# Event-driven price dynamics of Counter-Strike items

**Research question:** how do identifiable market events relate to item prices, and how do the timing, magnitude and persistence of reactions differ?

This project accompanies my MSc thesis in E-business at SGH Warsaw School of Economics. It examines Steam Community Market prices and trading activity across **62 unique series, 66 event–item observations and six event cases**. Event categories cover player attention, future supply, weapon utility and platform trading rules.

## Dataset scale

| Stage | Count |
|---|---:|
| Collected price-and-volume history records | 139,464 |
| Daily observations across the full collected histories | 119,306 |
| Daily price observations within the selected windows [−134,+30] | 10,396 |
| Unique market series | 62 |
| Event–item combinations | 66 |
| Events | 6 |

The full histories extend beyond the periods used in the event study. The 10,396 observations count available item–date prices within each event's estimation and event windows, not the number of returns in each test. Source records are aggregated market observations, not individual transactions. Event–item combinations are research units, not individual price records.

## What I built

1. A browser-based collector for Steam transaction-history observations.
2. A Python analysis pipeline for normalization, duplicate handling, currency conversion, data-quality screening and event-study calculations.
3. Statistical comparisons using one-sample and paired t-tests, with Wilcoxon checks.
4. Tables and visualizations supporting interpretation of the results and their limitations.

**Tools:** Python, pandas, NumPy, SciPy, matplotlib, requests and Playwright.

## Selected findings

The measure below is **100 × (exp(mean log CAR) − 1)**. It is not the arithmetic mean of individual percentage CARs.

| Event / group | Immediate reaction [0,+1] |
|---|---:|
| Gallery supply announcement — exposed items | +54.5% |
| Gallery — matched comparison items | +7.2% |
| M4A1-S utility change — affected items | −12.5% |
| M4A4 substitutes | +40.7% |
| Trade-up rule change — Covert inputs | +146.0% |
| Trade-up rule change — Gold outputs | −42.8% |

Supply and platform-rule events showed persistent repricing in the selected sample. Player-attention events produced more varied, often short-lived reactions. These are descriptive event-study findings: they do not establish an isolated causal effect or a realizable trading profit.

![Immediate group reactions](results/immediate_reactions.png)

[Full group-level results](results/group_results.csv) · [Methods and limitations](METHODOLOGY.md)

## Reproduce without a Steam account

Python 3.12 was used for verification. From this project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/chapter4_analysis.py --self-test
python run_offline.py
```

On Windows activate `.venv\Scripts\activate` instead. The offline runner uses the included sanitized market-history observations and NBP rates. It blocks HTTP requests and does not launch a browser. Outputs are written to `outputs/` and are excluded from version control.

- `04_group_window_car.csv`: includes arithmetic mean individual percentage CAR and mean log CAR.
- `16_thesis_group_metric.csv`: adds the transformed mean log CAR used in the thesis and this README.
- `05_one_sample_tests.csv` and `06_matched_comparisons.csv`: statistical tests on log CAR.

The original pipeline's `mean_car_pct` and `12_CHAPTER4_KEY_RESULTS.csv` use the arithmetic mean of individual percentage CARs. **Do not substitute these for the thesis metric.** Large individual moves can produce substantial differences.

## Collection code

`src/steam_scraper.py` collects a single item; `src/chapter4_analysis.py` also supports full-sample collection. Live collection requires Playwright Chromium (`python -m playwright install chromium`), an interactive Steam login and compliance with the source platform's access rules. The single-item collector was tested live on 11 December 2026 using AK-47 | Redline (Field-Tested). It returned 5,299 observations, aggregated into 4,677 daily records. Full-sample collection was not repeated for this release.

Browser profiles, cookies and login state must remain local. They are excluded from this repository. No account login is needed to review or reproduce the included analysis.

## Files

- `src/`: collector, analysis pipeline and sample configuration.
- `data/raw_cache/`: market price/date/volume observations only, plus historical NBP exchange rates.
- `results/`: selected regenerated table and chart.
- `METHODOLOGY.md`: research design, sources, interpretation and limitations.

## Scope and authorship

I designed the research, selected events and comparison groups, developed the data workflow, interpreted results and wrote the thesis. My supervisor reviewed and accepted the final results. Further development of the research with my supervisor is planned with a view to a scientific article. No article publication is claimed.

The full thesis and defense presentation are not included. Market data originate from third-party sources; this repository does not claim ownership of those observations or grant additional rights over them.
