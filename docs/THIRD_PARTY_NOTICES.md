# Third-party notices

## KuaiLive v1

- Dataset: KuaiLive, Zenodo v1, DOI `10.5281/zenodo.16565801`.
- Formal data paper: Qu et al., "KuaiLive: A Real-time Interactive Dataset for Live Streaming Recommendation," SIGIR 2026.
- Official project: https://imgkkk574.github.io/KuaiLive/
- Official repository: https://github.com/imgkkk574/KuaiLive
- Official record: https://zenodo.org/records/16565801
- Zenodo API: https://zenodo.org/api/records/16565801

On 2026-12-18, the project website/repository stated CC BY-NC-SA 4.0, while the
Zenodo API field `metadata.license.id` reported `cc-by-4.0`. The discrepancy is
preserved rather than silently resolved. This release conservatively follows
the stricter attribution, noncommercial and share-alike data-use boundary and
does not expand upstream rights. See `docs/LICENSE_AND_ATTRIBUTION.md`.

The dataset is not included. Do not commit raw files, derived user-level panels,
identifiers or comment text. KuaiLive obligations remain independent of the MIT
license for original repository code and CC BY 4.0 for original documentation.

## Python dependencies

NumPy, pandas, SciPy/statsmodels and Matplotlib retain their respective licenses.
This package does not relicense those dependencies. See the locked versions in
`requirements.txt` and each project's official license notice.

## Excluded assets

Private review records, unpublished manuscripts, restricted project assets and
third-party article PDFs are not part of the public release.
