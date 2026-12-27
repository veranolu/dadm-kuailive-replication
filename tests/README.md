# tests/

This directory contains the **classification & numerical correctness firewall**:

- `CLASSIFICATION_VALIDATION.md` — the independent reference for the GWKP
  classification rule and the six edge-case classes it must survive.
- `test_classification_definition.py` — executable tests that re-implement the
  rule from the paper text (integer algebra form) and probe normal samples,
  zero denominators, exact equality, floating-point boundaries, direction
  flips, and common-domain consistency.

The tests are **independent of `scripts/` and of the data files**, so they can
be audited in isolation.

Run them:

```bash
python tests/test_classification_definition.py     # standalone
pytest tests/                                      # pytest
```

Current status: 15/15 PASS in the PUBLIC_PACKAGE_TESTED_ENVIRONMENT
(Python 3.13.15).

Additional tests may be added here during review without touching production
scripts; if they reveal a discrepancy, treat it as a firewall breach and
re-certify the affected script before release.

Run `python tests/test_model_table_exports.py` to check the 67 stored aggregate rows against their display-table grouping in S13-S18. This does not fit models.
