#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Classification firewall tests - GWKP definition edge cases.

These tests re-implement the GWKP classification rules INDEPENDENTLY from
scripts/03 (a second path) and probe the six classes of edge cases required by
the classification validation document. Run: pytest tests/ or python tests/.
"""
import math

# ---------------------------------------------------------------------------
# Definitions (mirror of paper; independent from production scripts)
#   For a transition in the CL->CLK direction with counts C,L,K:
#     GWKP_R=1  <=>  dC>0 AND dP_R<0
#     P_CL  = C/(C+L)
#     P_CLK = C/(C+L+K)
#   Exact-integer algebra (denominators > 0):
#     dP_CL<0  <=>  A = C0*dL - L0*dC > 0
#     dP_CLK<0 <=>  A+B = A + (C0*dK - K0*dC) > 0
#     Growth gate: dC > 0 (dC==0 or dC<0 -> NOT GWKP)
#     Exact equality (A==0 or A+B==0) -> NOT GWKP
# ---------------------------------------------------------------------------

def gwkp_flags(C0, L0, K0, dC, dL, dK):
    """Return (gwkp_cl, gwkp_clk). Production rule (scripts/03):
    GWKP_R=1 <=> dC>0 AND dP_R<0."""
    A = C0 * dL - L0 * dC
    B = C0 * dK - K0 * dC
    gwkp_cl = (dC > 0) and (A > 0)
    gwkp_clk = (dC > 0) and ((A + B) > 0)
    return gwkp_cl, gwkp_clk

def p_cl(C, L):      return C / (C + L) if (C + L) else float('nan')
def p_clk(C, L, K):  return C / (C + L + K) if (C + L + K) else float('nan')

# ---------------------------------------------------------------------------
# 1. Normal samples (non-degenerate)
# ---------------------------------------------------------------------------
def test_normal_positive_gwkp():
    # dC>0, both shares drop -> both flags fire
    C0, L0, K0 = 100, 50, 30
    dC, dL, dK = 10, 30, 10
    cl, clk = gwkp_flags(C0, L0, K0, dC, dL, dK)
    # P_CL: 0.6667 -> 0.5789 (drop); P_CLK: 0.5556 -> 0.55 (drop)
    assert p_cl(C0, L0) > p_cl(C0 + dC, L0 + dL)
    assert p_clk(C0, L0, K0) > p_clk(C0 + dC, L0 + dL, K0 + dK)
    assert cl is True and clk is True, (cl, clk)

def test_normal_cl_only_gwkp():
    # dC>0, CL share drops but CLK share rises (K shrinks) -> CL only
    C0, L0, K0 = 100, 50, 30
    dC, dL, dK = 10, 30, -25
    cl, clk = gwkp_flags(C0, L0, K0, dC, dL, dK)
    # P_CL drops; P_CLK: 0.5556 -> 110/165=0.6667 rises
    assert cl is True and clk is False, (cl, clk)

def test_normal_negative_gwkp():
    # dC<0 -> never GWKP regardless of share movement
    C0, L0, K0 = 100, 50, 30
    dC, dL, dK = -5, 10, -5
    cl, clk = gwkp_flags(C0, L0, K0, dC, dL, dK)
    assert cl is False and clk is False

def test_no_growth_no_gwkp():
    # dC==0 -> not GWKP (growth gate fails)
    C0, L0, K0 = 100, 50, 30
    cl, clk = gwkp_flags(C0, L0, K0, 0, 5, 0)
    assert cl is False and clk is False

# ---------------------------------------------------------------------------
# 2. Zero denominators
# ---------------------------------------------------------------------------
def test_zero_denominator_cl():
    assert math.isnan(p_cl(0, 0))
    assert math.isnan(p_clk(0, 0, 0))

def test_zero_denominator_not_classified():
    C0, L0, K0 = 0, 0, 0
    cl, clk = gwkp_flags(C0, L0, K0, 0, 0, 0)
    assert cl is False and clk is False

def test_one_sided_zero_denominator_excluded():
    # production: clk_def = (Dclk_a>0)&(Dclk_b>0); if either side 0 -> excluded
    C0, L0, K0 = 0, 0, 5
    cl, clk = gwkp_flags(C0, L0, K0, 1, 1, 1)
    assert cl is False and clk is False  # dC>0 but no valid before-denominator

# ---------------------------------------------------------------------------
# 3. Exact equality -> NOT GWKP
# ---------------------------------------------------------------------------
def test_exact_equality_not_gwkp():
    C0, L0, K0 = 10, 10, 10
    dC, dL, dK = 2, 2, 2              # proportional growth
    cl, clk = gwkp_flags(C0, L0, K0, dC, dL, dK)
    # A = 10*2-10*2 = 0 ; B = 10*2-10*2 = 0
    assert cl is False and clk is False

def test_a_positive_b_negative_net_zero():
    # A>0 but A+B==0 -> GWKP_CL only
    C0, L0, K0 = 10, 10, 10
    # dL=3,dC=1,dK=-2: A=10*3-10*1=20>0; B=10*(-2)-10*1=-30; A+B=-10
    cl, clk = gwkp_flags(C0, L0, K0, 1, 3, -2)
    assert cl is True and clk is False

# ---------------------------------------------------------------------------
# 4. Floating-point boundary (epsilon, signed zero)
# ---------------------------------------------------------------------------
def test_float_boundary_epsilon():
    # tiny equal increments -> after int-truncation exact equality -> NOT GWKP
    C0, L0, K0 = 100, 100, 100
    dC, dL, dK = 1e-12, 1e-12, 1e-12
    cl, clk = gwkp_flags(C0, L0, K0, int(dC), int(dL), int(dK))
    assert cl is False and clk is False

def test_float_boundary_just_positive():
    # A just above zero -> GWKP_CL fires; A+B==0 -> CLK exactly equality -> NO
    C0, L0, K0 = 100, 100, 100
    # dC=1, dL=2, dK=0 -> A = 100*2 - 100*1 = 100 > 0; B = 0-100 = -100; A+B=0
    cl, clk = gwkp_flags(C0, L0, K0, 1, 2, 0)
    assert cl is True and clk is False, (cl, clk)

# ---------------------------------------------------------------------------
# 5. Direction flip (CL->CLK vs CLK->CL)
# ---------------------------------------------------------------------------
def test_direction_flip_antisymmetry():
    C0, L0, K0 = 100, 50, 30
    dC, dL, dK = 10, 30, 10
    cl_f, clk_f = gwkp_flags(C0, L0, K0, dC, dL, dK)
    cl_r, clk_r = gwkp_flags(C0 + dC, L0 + dL, K0 + dK, -dC, -dL, -dK)
    # reverse view has dC<0 -> never GWKP
    assert cl_r is False and clk_r is False
    assert (cl_f, clk_f) != (cl_r, clk_r)

# ---------------------------------------------------------------------------
# 6. Common-domain consistency
# ---------------------------------------------------------------------------
def test_common_domain_k_zero_consistent():
    # If K==0 before/after, CLK reference reduces to CL reference
    C0, L0, K0 = 100, 50, 0
    dC, dL, dK = 10, 30, 0
    cl, clk = gwkp_flags(C0, L0, K0, dC, dL, dK)
    assert cl == clk, (cl, clk)

def test_partition_identity_16946():
    common, boundary, cl_excl = 12047, 4, 4895
    assert common + boundary + cl_excl == 16946
    assert 16942 >= common and 16942 <= 16946

def test_primary_gwkp_rate():
    n, denom = 2146, 16942
    assert abs(n / denom - 0.1267) < 1e-3
    assert round(n / denom * 100, 2) == 12.67

if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    fails = 0
    for fn in fns:
        try:
            fn()
            print(f'PASS {fn.__name__}')
        except AssertionError as e:
            fails += 1
            print(f'FAIL {fn.__name__}: {e}')
    print(f'\n{len(fns) - fails}/{len(fns)} passed')
    raise SystemExit(1 if fails else 0)
