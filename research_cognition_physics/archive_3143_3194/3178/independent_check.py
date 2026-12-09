"""Distinguish two charge-storage laws invisible to all pure-species calibrations."""
import argparse
import importlib.util
import json
from math import isqrt
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def exchange_solver():
    spec = importlib.util.spec_from_file_location("pair3175", HERE.parent / "3175" / "check.py")
    solver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solver)
    return solver


def run():
    solver = exchange_solver()
    scale = solver.SCALE
    sea = json.loads((HERE.parent/"3174"/"independent_results.json").read_bytes())
    bounds = sea["canonical_sector_comparisons"][0]["energy_interval_micro_J"]
    same_site = np.diag(np.eye(4, dtype=np.int64).ravel())
    pure = sorted(set(range(0, 12, 2)) | set(range(0, 12, 3)))
    for q in pure:
        assert solver.rotor(q)[0] == solver.rotor(5*q)[0]
    records = []
    for multiplier, sign in ((1, 1), (5, -1)):
        # eps = 6*t_g, so U/t_g = 3 +/- sqrt(27). Integer error <1/scale.
        u = 3*scale + sign*isqrt(27*scale**2)
        sectors = []
        for r in range(12):
            a, b = solver.pair_matrix(r, 0, [-2, 3])
            a -= u*same_site
            h = (a+1j*b)/scale
            values, modes = np.linalg.eigh(h)
            lo, hi = solver.certify(a, b, values[0])
            # Four-particle static energy is in micro-J, pair in micro-t_g.
            lower = bounds[r % 6][0]*100 + lo
            upper = bounds[r % 6][1]*100 + hi
            state = modes @ (np.exp(-6j*values)*modes[0].conj())
            sectors.append((lower, upper, float(abs(state[10])**2)))
        winner = min(range(12), key=lambda r: sectors[r][1])
        gap = min(sectors[r][0] - sectors[winner][1] for r in range(12) if r != winner)
        assert gap > 0
        records.append({"harmonic": multiplier, "U_over_tg": round(u/scale, 8),
                        "minimum_flux": winner, "guaranteed_gap_micro_J": int(gap//100),
                        "opposite_corner_at_six_5_11": [round(sectors[r][2],8) for r in (5,11)]})
    return {"indistinguishable_all_pure_charges_mod12": pure,
            "unfixed_even_energy_arguments_mod_sign": [1,5],
            "epsilon_over_guide_hopping": 6, "guide_hopping_over_ring_J": 0.01,
            "predictions": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = run()
    if parser.parse_args().check:
        assert data == json.loads((HERE/"independent_results.json").read_bytes())
        print("3178 two positive compact charge stores, all pure tests and mixed pair checked")
    else:
        print(json.dumps(data,indent=2))
