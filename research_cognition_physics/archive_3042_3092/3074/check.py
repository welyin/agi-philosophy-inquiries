"""Thermal backreaction of balanced material clocks on their own static signal."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def susceptibility(t, gap, g):
    z = gap/(2*t)
    return g*g/(2*t*math.cosh(z)**2)


def bisect(fn, lo, hi):
    assert fn(lo)*fn(hi) < 0
    for _ in range(64):
        mid = (lo+hi)/2
        if fn(lo)*fn(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo+hi)/2


def cell_free_energy(phi, t, gap, g):
    energies = [gap*(i+j)+g*phi*(i-j) for i,j in itertools.product((0,1), repeat=2)]
    return -t*math.log(sum(math.exp(-e/t) for e in energies))


def run(cfg):
    cell, test = cfg["cell"], cfg["test"]
    gap, g, k, b = (cell[key] for key in ("gap","slope","gradient_stiffness","restoring_curvature"))
    assert cell["positive_quartic"] > 0
    side = test["cube_side"]
    source = np.zeros((side,side,side))
    source[0,0,0], source[side//2,0,0] = 1,-1
    axis = 4*np.sin(np.pi*np.fft.fftfreq(side))**2
    lam = axis[None,None,:]+axis[None,:,None]+axis[:,None,None]
    longest = k*float(axis[1])

    def eff(t):
        return b-susceptibility(t,gap,g)

    records = []
    for t in test["temperatures"]:
        m = eff(t)
        h = 1e-4
        finite = (cell_free_energy(h,t,gap,g)+cell_free_energy(-h,t,gap,g)-2*cell_free_energy(0,t,gap,g))/h**2
        assert abs(finite-(m-b)) < 2e-7
        row = {"temperature":t,"clock_susceptibility":b-m,"material_curvature":m,
               "lowest_nonuniform_stiffness":longest+m,"uniform_linearly_stable":m > 0}
        if m > 0:
            field = np.fft.ifftn(np.fft.fftn(source)/(k*lam+m)).real
            elastic = sum(2*field-np.roll(field,1,a)-np.roll(field,-1,a) for a in range(3))
            assert np.max(np.abs(k*elastic+m*field-source)) < 2e-13
            first, second = (float(field[i,0,0]) for i in test["read_cells"])
            row.update(readout_per_unit_source=[first,second], second_to_first=second/first)
        records.append(row)

    x_peak = bisect(lambda x:2*x*math.tanh(x)-1, .01, 2)
    peak_t = gap/(2*x_peak)
    t0, t1 = test["temperatures"][0], test["temperatures"][-1]
    delta = abs(susceptibility(t0,gap,g)-susceptibility(t1,gap,g))
    tol = test["target_fraction"]
    stable_min_error = delta/(longest+delta)
    optimal_clamped_error = delta/(math.hypot(longest,delta)+longest)
    assert optimal_clamped_error < stable_min_error
    allowed_spread = 2*tol*longest/(1-tol*tol)
    assert delta > allowed_spread
    return {"thermal_states":records,"susceptibility_peak_T":peak_t,
            "peak_susceptibility":susceptibility(peak_t,gap,g),
            "two_roots_of_zero_curvature":[bisect(eff,.02,peak_t),bisect(eff,peak_t,8)],
            "longest_mode_bare_gradient_stiffness":longest,
            "two_temperature_spread":delta, "allowed_spread_at_target_with_mean_fixed":allowed_spread,
            "minimax_error_with_fixed_mean":optimal_clamped_error,
            "minimax_error_requiring_nonnegative_uniform_stiffness":stable_min_error}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
