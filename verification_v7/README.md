# P4 IEEE V7.2 verification addendum (candidate)
This is an additive verification package for K04 V6.5, not a replacement release, and not a new raw-event reproduction claim. All included data are aggregates. The underlying private input panels are not redistributed. Preserve upstream licensing restrictions and K04 attribution; review this addendum before public release.

## Exact classifier (Python standard library)
Run with private certified equal and historical balanced panel CSVs:
```
python P4_DADM_Exact_Classifier_Validation.py --equal /path/equal.csv --historical /path/historical.csv --output exact_audit.json
```
Checks all nominal adjacent transitions under CL, CLK and CLKG against rational arithmetic, plus constructed cases. S31 is derived from the growth strata in the JSON. No model selection or new primary estimate.

## Independent numerical verification
```
python audit_k04_ols.py --repo /path/unpacked_K04 --panels-root /path/private_work --out /path/aggregate_output
```
Requires NumPy and pandas. Uses K04's registered design/sample construction, then an independent centered/scaled NumPy least-squares solver and HC1 sandwich covariance. All 67 models and 536 registered fields pass the six-decimal display tolerance. This script does not replace K04's statsmodels pipeline. The independent workspace lacked statsmodels; the full seven-stage run could not be repeated unmodified. Bootstrap, extended analysis and S28–S30 recovery passed, as did 15 classification and two time-window tests. No final continuous raw-event run is certified.

## Binding
The 42 V6.5 table/figure assets are retained, with S31 added, giving 43 table/figure assets retained through V7.2 (excluding equation tables). This folder is integrated into the candidate; the final release still requires author-confirmed creator metadata and publication identifiers. Do not overwrite original K04 or publish private QA files. The real repository/release/DOI remain author-controlled. 

## V7.2 incremental boundary
K05 synchronized metadata and the 43-asset trace only. No private panels were
available in this handoff, so the full exact-panel and independent OLS commands
above were not rerun. Their archived aggregate evidence is inherited, while
`raw_event_clean_run=false` remains unchanged.

The candidate 1.1.0-rc.3 refreshes this directory checksum list after documentation edits. The archived verification data, scripts and numeric results remain unchanged.
