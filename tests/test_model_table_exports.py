"""Check display table membership, not model fitting."""
import csv
from pathlib import Path
from decimal import Decimal

ROOT = Path(__file__).resolve().parents[1] / "outputs"
def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))

def main():
    models = read(ROOT / "watch_models_67_actual.csv")
    full = {r["model_id"]: r for r in models}
    assert len(models) == len(full) == 67
    groups = {
        "S13": [f"EQ7D_M{i}" for i in range(1, 6)],
        "S14": [f"COMMON_M{i}" for i in range(1, 6)],
        "S15": [f"{u}_M{i}" for u in ["UNIT_MS", "UNIT_SECONDS", "UNIT_HOURS", "RAW_LINEAR", "STD_Y"] for i in range(1, 6)] + [f"DROP_ZERO_TOTAL_M{i}" for i in range(1, 4)] + ["ZERO_AS0_M4", "ZERO_AS0_M5"],
        "S17": [f"HIST_ORIG_M{i}" for i in range(1, 6)],
        "S18": [f"HIST_CORR_M{i}" for i in range(1, 6)],
    }
    assigned = {m for ids in groups.values() for m in ids}
    groups["S16"] = [r["model_id"] for r in models if r["model_id"] not in assigned]
    all_ids = []
    for name in sorted(groups):
        rr = read(ROOT / "tables" / f"{name}_models.csv")
        ids = [r["model_id"] for r in rr]
        assert ids == groups[name], (name, ids)
        for r in rr:
            ref = full[r["model_id"]]
            for key in ["N", "N_GWKP"]:
                assert int(r[key]) == int(ref[key]), (name, r["model_id"], key)
            for key in ["coefficient_D", "robust_SE", "CI_lower", "CI_upper", "p_value", "R_squared"]:
                a, b = Decimal(r[key]), Decimal(ref[key])
                assert abs(a-b) <= Decimal("1e-13") * max(Decimal(1), abs(b)), (name, r["model_id"], key)
        all_ids.extend(ids)
        print(f"PASS {name}: {len(ids)} rows")
    assert len(all_ids) == len(set(all_ids)) == 67 and set(all_ids) == set(full)
    print("PASS 67 unique rows / 536 fields; display export membership only.")

if __name__ == "__main__":
    main()
