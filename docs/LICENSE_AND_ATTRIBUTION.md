# License and attribution — 1.1.0-rc.3

## Author-approved release layers

| Layer | Included material | Release terms |
|---|---|---|
| Original code | `run_all.py`, `scripts/`, `tests/` | MIT License |
| Original documentation | `README.md`, `docs/`, `data/README.md` | CC BY 4.0 |
| Certified aggregate evidence | `expected/`, aggregate CSV/JSON files, tables and quantitative figures in `outputs/` | Authorized for public release; third-party data terms still apply |
| Raw events and user-level panels | None included | Excluded from public release |
| Final figure assets | `manuscript_assets/figures/` | Authorized original documentation assets; CC BY 4.0 |
| Manuscript DOCX/PDF, supplementary DOCX/PDF and private QA | None included | Excluded from public release |

The MIT and CC BY choices apply only to the authors' original material. They do
not relicense KuaiLive, Python dependencies or any third-party work.

## KuaiLive source-license discrepancy

Both official sources below were accessed on **2026-12-18**:

1. Project website and official repository:
   - https://imgkkk574.github.io/KuaiLive/
   - https://github.com/imgkkk574/KuaiLive
   - The license section states **Creative Commons
     Attribution-NonCommercial-ShareAlike 4.0 International
     (CC BY-NC-SA 4.0)**.
2. Zenodo API record:
   - https://zenodo.org/api/records/16565801
   - Dataset DOI: `10.5281/zenodo.16565801`.
   - The machine-readable field `metadata.license.id` is **`cc-by-4.0`**.

These official fields remain inconsistent. This package does not decide which
upstream statement controls and does not broaden either permission. For
conservative data-related handling, it follows the stricter **attribution,
noncommercial and share-alike (NC-SA) boundary**. Users should check the current
upstream terms and seek clarification from the KuaiLive rights holders when
needed.

No KuaiLive raw archive, event-level record, user-level panel, personal
identifier or comment text is redistributed here. Aggregate statistics and
figures are included within the authors' approved public-release scope; this is
not a grant of rights to redistribute the underlying dataset.

## Required attribution

When using KuaiLive, cite its official data paper and dataset record:

Qu, Changle; Dai, Sunhao; Guo, Ke; Zhang, Xiao; Zhao, Liqin; Wang, Shijun;
Niu, Yanan; Hu, Lantao; Li, Han; Xu, Jun. "KuaiLive: A Real-time Interactive
Dataset for Live Streaming Recommendation." SIGIR 2026.
Dataset: https://doi.org/10.5281/zenodo.16565801.

For this replication release, cite the authors and version recorded in
`CITATION.cff`. A repository URL or release DOI must be added only after the
author's real GitHub/Zenodo publication supplies it.

## Dependencies

NumPy, pandas, SciPy, statsmodels and Matplotlib retain their own licenses.
Installing or using them does not place them under this repository's MIT or
CC BY terms.
