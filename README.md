# Growth Without Keeping Pace — IEEE V7.2 release candidate 1.1.0-rc.3

**Unpublished release candidate; author and citation metadata require final confirmation before publication.** This repository reproduces the
computational evidence for the V7.2 manuscript, "Growth Without Keeping Pace: Dual-Axis Engagement Analytics in Live-Streaming Systems."
Original code is MIT licensed and original documentation is CC BY 4.0. No raw
KuaiLive records, user-level panels, personal identifiers, comment text,
credentials, private QA records, manuscript DOCX files, or article PDFs are
included. No public repository URL, release, or DOI has been invented.

## Scientific specification

- Primary windows are three equal seven-day Beijing-time intervals:
  `[2025-05-05, 2025-05-12)`, `[2025-05-12, 2025-05-19)`, and
  `[2025-05-19, 2025-05-26)`.
- Historical unequal windows are sensitivity analyses only.
- Exact integer cross-products define directional classification. Proportion
  equality is keeping pace; zero denominators and undefined transitions are
  handled separately.
- User-cluster percentile bootstrap: 5,000 draws, seed `20261002`.
- Watch outcomes use OLS/HC1, log1p milliseconds, W2 baseline adjustment, and
  the frozen no-click missingness rule. Duration refers to click-to-watching
  events, not complete viewing sessions.
- All 67 registered model specifications are executed without model selection.

## Verification status and boundary

The inherited V6.5 downstream entrypoint was run continuously on the same real
KuaiLive-derived panels: all seven downstream stages exited zero; 67/67 models,
536/536 registered numeric fields, and 38/38 combined checks passed. The 38
checks include exact integer/typed-cell comparisons, floating-point tolerance
comparisons, file-display checks, and noncomputed conceptual/schema items; they
are not all independent numerical recomputations.

This successful run used `--skip-build` and therefore has
`raw_event_clean_run=false`. It is not represented as a final continuous run
from official raw events. Earlier raw-event reconstruction and downstream
certification evidence exist, but the final repaired V6.5 entrypoint has not
been rerun continuously from raw events with every stage green.

## Data acquisition and license

KuaiLive v1 is available from Zenodo record `16565801`, DOI
`10.5281/zenodo.16565801`. The official archive has 858,240,251 bytes and MD5
`9f0f13950f677a0d9d2224c3e7abb553`.

The official project website/repository states CC BY-NC-SA 4.0, while the
Zenodo API reports `cc-by-4.0`. Both fields were accessed on 2026-12-18. This
unresolved discrepancy and the conservative NC-SA handling are documented in
`docs/LICENSE_AND_ATTRIBUTION.md`. This package does not expand upstream
permissions. Raw data and derived user-level data must remain outside the
repository.

If the official archive is already local, extract it and pass the directory
containing `click.csv`, `like.csv`, `comment.csv`, `gift.csv`, and `user.csv`
to `--raw-dir`. Otherwise, on a suitable machine:

```bash
python scripts/acquire_data.py --dest /private/path/KuaiLive
```

## Locked environment and one-command run

Python 3.11+ is required; CI uses Python 3.12. Dependency versions are locked in
`requirements.txt`.

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_all.py --raw-dir "D:\private\KuaiLive" --work-dir "D:\private\P4_run"
```

Linux/macOS:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python3 run_all.py --raw-dir /private/KuaiLive --work-dir /private/P4_run
```

`--work-dir` must be private and outside the repository. Run the pipeline in a separate working copy: it replaces the aggregate files under `outputs/`; do not commit regenerated output or private work files automatically. It receives user-level panels and logs.
`outputs/` receives aggregate results, tables, and figures only.
`--skip-build` reuses existing private panels and is explicitly reported as not
being a raw-event clean run.

## Outputs and traceability

The entrypoint executes both panel constructions when raw data are supplied,
classification, bootstrap analysis, all 67 models, V6.5-derived recovery Tables S28-S30,
aggregate table exports, nine computed/evidence-summary figures, and validation.
Figure 1 is conceptual and is not computationally reproduced. Figure 5 contains
one schematic panel and two aggregate-evidence panels; Figure S5 is an evidence
summary. Final manuscript figure assets are under `manuscript_assets/figures/`;
independently generated versions are under `outputs/figures/`.

- `outputs/results.json`: primary and historical metrics
- `outputs/extended_panel_actual.json`: independent integer-cross-product audit
- `outputs/watch_models_67_actual.csv`: aggregate model results
- `outputs/watch_models_67_comparison.csv`: 536-field comparison
- `outputs/S28_wave_reference_prevalence.csv`: Table S28
- `outputs/S29_zero_configuration_reclassification.csv`: Table S29
- `outputs/S30_historical_bootstrap_summary.csv`: Table S30
- `outputs/validation_checks.csv`: per-output validation status and comparison type
- `docs/TRACE_MATRIX.csv`: every main/SM table and figure, source, script, and status

Frozen expected aggregates under `expected/` are never overwritten. Mismatches
are reported rather than silently repaired.

## Release boundaries

The public package includes certified aggregate results, bootstrap aggregate
archives, all 67 model results, aggregate tables, computed figures, and final
figure assets. Raw events, user-level panels, identifiers, comment text, and
private QA evidence remain excluded. The actual GitHub URL, release tag, and
Zenodo DOI must come from the author's real publication; `zenodo/metadata.json`
keeps unknown DOI and repository fields null until then.

## IEEE V7.2 binding (additive)

The V7.2 scientific specification and all 67 registered models remain unchanged from V7.1 and the certified V6.5 scientific core.
The IEEE presentation retains all 43 table/figure assets from V7.1: five main figures,
two main tables, five SM figures, and SM Tables S1-S31. The V7.2 main-text edits
are limited to Fig. cross-reference style and pending-publication wording; the accompanying V7.2 supplementary material includes presentation-only quality corrections, without scientific changes. Captions and result-file
paths were checked against the 43-row trace matrix. No scientific output changed.
Main tables are styled as Table I and Table II. No underlying models or frozen
outputs were overwritten. The verification_v7/ directory adds a separate exact
integer vs rational oracle implementation and independent NumPy OLS/HC1 backend,
with aggregate audit evidence. See verification_v7/README.md for commands.
The latter uses the frozen K04 design/sample construction, not an independent
model-selection pipeline. The native K04 seven-stage run and 38 checks refer to
the certified downstream run, not new raw-event certification. The V7 exact
classifier/OLS verification does not upgrade raw_event_clean_run=false.

This package is unpublished and is not an assertion of repository or DOI
registration. Confirm final authors, publication date, DOI and repository on
actual release. Whole-package hashes and the manifest are refreshed.

## Data Availability and release status (V7.2)

KuaiLive v1 remains available under its own upstream terms at
https://doi.org/10.5281/zenodo.16565801. Public release and permanent archival
deposit of this replication package are pending author action. No GitHub
repository, GitHub Release, Zenodo record, release DOI, or version DOI has been
created by this engineering update. `CITATION.cff` and `zenodo/metadata.json`
remain unpublished-candidate metadata; final creators and release date require
author confirmation.

K05 did not rerun the 67 models, reconstruct panels, recompute bootstrap draws,
or alter any model, result, or figure asset. Existing aggregate outputs were
validated against frozen expectations; private-panel-dependent audits and the
continuous raw-event-to-output run remain OPEN.

## Candidate 1.1.0-rc.3 release-engineering correction

This candidate corrects the manuscript title, file-level checksums (including the nested verification manifest), and table-export membership. The ten RAW_LINEAR and STD_Y model rows belong to Table S15, not S16; all coefficients, standard errors, confidence intervals, p-values, R-squared values and sample counts are unchanged. S13-S18 now contain 5, 5, 30, 17, 5 and 5 rows, respectively. The new export-membership test checks these groupings against all 67 stored model rows. No model fitting, panel reconstruction or bootstrap recomputation was undertaken for this correction. The frozen numerical record and all figure files remain unchanged. This is still an unpublished release candidate. Final creators, copyright/permissions and actual publication identifiers must be confirmed before public release.
