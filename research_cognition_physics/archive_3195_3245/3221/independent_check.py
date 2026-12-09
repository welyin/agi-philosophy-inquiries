"""Passive half-period recoil for the original 24 matter states and all 192 oscillators."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = runpy.run_path(str(HERE.parent / "3217" / "check.py"))
OPS = [(0, 3), (0, 6), (0, 12), (0, 1), (1, 2)]
TITLES = ["Q3_to_24", "Q21_to_24", "Q3_to_21", "neutral_3_to_42", "neutral_42_to_24"]


def compute(route):
    seed, _ = SOURCE["prepare"](route)
    all_forces, all_e, sources = [], [], []
    for mask in range(8):
        ops = [p for i, p in enumerate(SOURCE["CTRL"]) if mask >> i & 1]
        bits = SOURCE["OLD"]["swap"](seed, ops)
        for position in SOURCE["RAIL"]:
            _, s, f, en = SOURCE["static"](bits, position)
            assert np.allclose(SOURCE["static"](bits ^ SOURCE["MASK"], position)[2], f)
            all_forces.append(f)
            all_e.append(en)
            sources.append(s)
    source_changes = np.array([sources[b] - sources[a] for a,b in OPS])
    changes = np.array([all_forces[b] - all_forces[a] for a,b in OPS])
    assert np.array_equal(source_changes[0], source_changes[1]+source_changes[2])
    assert np.array_equal(source_changes[0], source_changes[3]+source_changes[4])
    assert np.allclose(changes[0], changes[1]+changes[2])
    assert np.allclose(changes[0], changes[3]+changes[4])
    assert np.linalg.matrix_rank(changes, tol=1e-10) == 3

    omega = SOURCE["OMEGA"]
    duration = math.pi / omega
    v = SOURCE["V"]
    vnorm = abs(v[0,3])*(3+math.sqrt(2))
    assert abs(max(np.linalg.eigvalsh(v))-vnorm) < 1e-14
    diagonal = np.array([(f[3]-f[24])/math.sqrt(2) for f in all_forces])
    scale = np.ptp(diagonal) / 2
    # The material graph is bipartite in popcount(mask)+rail position.
    odd = np.array([((i//3).bit_count()+i%3)%2 for i in range(24)])
    assert np.all(odd[np.nonzero(v)[0]] != odd[np.nonzero(v)[1]])
    # Difference of two initial states has trace norm 2; all even orders vanish.
    tail = 2*scale*(2*vnorm)**3*math.cosh(2*vnorm*duration)*duration**4/24
    result = {}
    for key, (a,b), df in zip(TITLES, OPS, changes):
        delta = diagonal[b]-diagonal[a]
        g = v[a,b]
        d2 = float(df @ df)
        bias = abs(df @ (all_forces[0]-(all_forces[a]+all_forces[b])/2))
        max_phase = abs(all_e[b]-all_e[a])*duration + bias/omega
        overlap_error = d2/omega + max_phase**2/2
        nominal = 2*g*delta*(1-math.cos(omega*duration))/omega**2
        error = abs(g*delta)*duration**2*overlap_error + tail
        assert nominal > error
        # Norm of the omitted integrated force <= scale*T after centering at a scalar.
        sigma_upper = 1/math.sqrt(2*omega) + scale*duration
        # Independent preparation; a conservative Chebyshev bound per pair of sample means.
        samples99 = math.ceil(8*sigma_upper**2 / (0.01*(nominal-error)**2))
        result[key] = {
            "initial_static_force_jump": float(delta),
            "source_endpoints_full_order_3_21_24_42": source_changes[TITLES.index(key),[3,21,24,42]].tolist(),
            "energy_detuning_Jzz": float(all_e[b]-all_e[a]),
            "force_distance_squared": d2,
            "differential_impulse_nominal": float(nominal),
            "strict_differential_impulse_bounds": [float(nominal-error), float(nominal+error)],
            "99_percent_sufficient_shots_per_sign": int(samples99),
        }
    return {"rows":result, "force_slope_rank_all_192_modes":3,
            "material_keyed_sources":64, "material_keyed_edges":128,
            "time_hbar_over_Jzz":duration, "gaussian_zero_point_sigma_p":1/math.sqrt(2*omega),
            "all_orders_after_one_impulse_error":tail}


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return float(f"{x:.10g}") if isinstance(x,float) else x


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    backgrounds=SOURCE["INP"]["background_preparations"]
    out=rounded({k:compute(v) for k,v in backgrounds.items()})
    path=HERE/"independent_results.json"
    if args.check:
        assert out==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print("3221 passive impulses and current-blind directions verified")

