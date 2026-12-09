"""3437. Open two-node line with one number-conserving tunnel dipole."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def solve(q, t, d, size):
    c1, c2, ell = (INPUT[key] for key in ("C1", "C2", "L"))
    total = c1 + c2
    reduced = c1 * c2 / total
    w = 1 / math.sqrt(ell * reduced)
    pz = math.sqrt(reduced * w / 2)
    p = pz * np.diag(np.sqrt(np.arange(1, size)), 1)
    p = np.kron(p + p.T, np.eye(2))
    z = np.tile([1., -1.], size)
    x = np.kron(np.eye(size), np.array([[0., 1.], [1., 0.]]))
    diagonal = (w * (np.repeat(np.arange(size), 2) + .5)
                + q**2 / (2 * total) + d**2 / (2 * c1) - q * d * z / total)
    h = np.diag(diagonal) - t * x - (d / c1) * p * z
    vals, states = np.linalg.eigh(h)
    ground = states[:, 0]
    zz = states.T @ (z * ground)
    pp = states.T @ (p @ ground)
    gaps = vals[1:] - vals[0]
    common = -d * zz[1:] / total
    strength = 2 * common**2 / gaps
    xx = float(ground @ (x @ ground))
    curv = 1 / total - strength.sum()
    v1 = pp[1:] / c1 - d * zz[1:] / c1
    v2 = -pp[1:] / c2
    lines = []
    for i in range(2):
        ratio = v1[i] / v2[i]
        assert abs(ratio - (1 - ell * c2 * gaps[i]**2)) < 2e-10
        lines.append({"omega": gaps[i], "V1_weight": v1[i]**2, "V2_weight": v2[i]**2,
                      "V1V2_cross": v1[i] * v2[i], "V1_over_V2": ratio,
                      "common_curvature_strength": strength[i]})
    z_first = (gaps * zz[1:]**2).sum()
    p_first = (gaps * pp[1:]**2).sum()
    assert abs(z_first - 2 * t * xx) < 2e-10
    assert abs(p_first - 1 / (2 * ell)) < 2e-10
    residual = abs(d) * pz * math.sqrt(size) / c1 * np.linalg.norm(states[-2:, :3], axis=0)
    return {"E": vals[0], "gate_curvature": curv, "mean_Z": zz[0],
            "node1_free_charge": c1 * q / total + pp[0],
            "node2_free_charge": c2 * q / total - pp[0],
            "mean_X": xx, "lines": lines, "sumrule_Z_first": z_first,
            "two_line_fraction": strength[:2].sum() / strength.sum(),
            "tail_actual": strength[2:].sum(),
            "tail_bound_from_X_and_second_gap": 2 * max(0, (d / total)**2 * z_first
                                              - np.sum(gaps[:2] * common[:2]**2)) / gaps[1]**2,
            "max_boundary_residual_first_three": residual.max()}


def matched(curvature, w1, observable):
    t = INPUT["other_t"]
    lo, hi = INPUT["match_d_interval"]
    size = INPUT["cutoffs"][-1]

    def calculate(d):
        a = solve(0, t, d, size)
        b = solve(1, t, d, size)
        return a["gate_curvature"], b["E"] - a["E"]

    idx = {"curvature": 0, "first_charge": 1}[observable]
    target = (curvature, w1)[idx]
    assert calculate(lo)[idx] > target > calculate(hi)[idx]
    for _ in range(46):
        mid = (lo + hi) / 2
        if calculate(mid)[idx] > target:
            lo = mid
        else:
            hi = mid
    d = (lo + hi) / 2
    a = solve(0, t, d, size)
    b = solve(1, t, d, size)
    c = solve(2, t, d, size)
    return {"d": d, "t": t, "gate_curvature": a["gate_curvature"], "W1": b["E"] - a["E"],
            "W2": c["E"] - b["E"], "first_two_AC": [p["omega"] for p in a["lines"]]}


def compute():
    t, d = INPUT["t"], INPUT["d"]
    sectors = [solve(q, t, d, INPUT["cutoffs"][-1]) for q in INPUT["charges"]]
    w1 = sectors[1]["E"] - sectors[0]["E"]
    w2 = sectors[2]["E"] - sectors[1]["E"]
    curv = sectors[0]["gate_curvature"]
    errors = []
    for size in INPUT["cutoffs"][:-1]:
        variations = []
        for q, ref in zip(INPUT["charges"], sectors):
            other = solve(q, t, d, size)
            variations.extend(abs(other[k] - ref[k]) for k in ("E", "gate_curvature"))
            for i in range(2):
                for key in ("omega", "V1_weight", "V2_weight", "V1_over_V2"):
                    variations.append(abs(other["lines"][i][key] - ref["lines"][i][key]))
        errors.append({"cutoff": size, "max_change": max(variations)})
    ex = INPUT["stockklauser"]
    det = math.sqrt(ex["resonator_GHz"]**2 - ex["two_t_GHz"]**2)
    split = 2 * ex["g0_MHz"] * ex["two_t_GHz"] / ex["resonator_GHz"]
    assert errors[0]["max_change"] < 1e-9
    assert 1 + sectors[0]["lines"][0]["V1_over_V2"] > 0
    assert 1 + sectors[0]["lines"][1]["V1_over_V2"] < 0
    return {"charge_costs": [w1, w2], "sectors": sectors, "convergence": errors,
            "matched_curvature": matched(curv, w1, "curvature"),
            "matched_first_charge": matched(curv, w1, "first_charge"),
            "external_experiment": {"abs_detuning_prediction_GHz": det,
                                    "resonant_lossless_split_prediction_MHz": split,
                                    "pred_minus_readout_MHz": split - ex["observed_peak_separation_MHz"]}}


def equivalent(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=2e-9, abs_tol=2e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = compute()
    path = HERE / "results.json"
    if parser.parse_args().check:
        assert equivalent(result, json.loads(path.read_text(encoding="utf-8")))
        print("3437 OK: integer-charge sectors, signed AC ports, static response and controls")
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                   default=lambda x: x.item()) + "\n", encoding="utf-8")
