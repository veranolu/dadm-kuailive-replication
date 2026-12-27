#!/usr/bin/env python3
"""Boundary-unit tests for primary and historical panel builders (no scientific data)."""
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def main():
    for name in ["build_equal7d", "build_historical"]:
        module = load(name)
        s0, w2, w3, w4 = module.build_wave_bounds()
        ts = np.array([s0 - 1, s0, w2 - 1, w2, w3 - 1, w3, w4 - 1, w4], dtype=np.int64)
        actual = module.wave_of(ts, s0, w2, w3, w4).tolist()
        expected = [0, 1, 1, 2, 2, 3, 3, 0]
        assert actual == expected, (name, actual, expected)
        assert w2 - s0 == (7 if name == "build_equal7d" else 6 + 8 / 24) * 86400000
        assert w3 - w2 == 7 * 86400000
        assert w4 - w3 == (7 if name == "build_equal7d" else 7 + 16 / 24) * 86400000
        print(f"PASS {name}: left-closed/right-open Beijing-time boundaries")

if __name__ == "__main__":
    main()
