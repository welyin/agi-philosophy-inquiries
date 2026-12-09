"""Two-ion receiver holdout and exchange counting statistics, in axial quanta."""
import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def counting(eta, hot, cold):
    gain = eta * hot * (1 + cold)
    loss = eta * cold * (1 + hot)
    center = 1 + gain + loss
    disc = math.sqrt(center**2 - 4 * gain * loss)
    rp, rm = 2 * gain / (center + disc), 2 * loss / (center + disc)
    p0 = 1 / disc
    p_forward = p0 * rp / (1-rp)
    p_reverse = p0 * rm / (1-rm)
    assert math.isclose(p0 + p_forward + p_reverse, 1.0)
    mean = p0 * (rp/(1-rp)**2 - rm/(1-rm)**2)
    assert math.isclose(mean, eta * (hot-cold))

    # Independent Fourier inversion of the thermal two-mode characteristic function.
    grid = np.arange(4096) * (2j * np.pi / 4096)
    z = np.exp(grid)
    spectrum = 1 / (1 + gain*(1-z) + loss*(1-1/z))
    weights = np.fft.fft(spectrum).real / len(z)
    assert np.allclose(weights[[0, 1, -1]], [p0, p0*rp, p0*rm], atol=2e-13)
    # Independent trace: second-quantized rotation in the one-particle space.
    t, r = math.sqrt(1-eta), math.sqrt(eta)
    rotation = np.array([[t,-r],[r,t]])
    fugacity = np.diag([hot/(1+hot), cold/(1+cold)])
    for idx in (155, 1001, 2048):
        phase = np.diag([1,z[idx]])
        monodromy = rotation.T @ phase @ rotation @ phase.conj().T @ fugacity
        trace = np.linalg.det(np.eye(2)-fugacity) / np.linalg.det(np.eye(2)-monodromy)
        assert abs(trace-spectrum[idx]) < 2e-13
    return {"p_positive": p_forward, "p_zero": p0, "p_negative": p_reverse,
            "p_plus_one": p0*rp, "p_minus_one": p0*rm,
            "plus_over_minus_one": rp/rm, "mean_net": mean,
            "variance": gain + loss + mean**2,
            "ideal_trials_for_one_negative_with_probability_0.95":
                math.ceil(math.log(0.05) / math.log1p(-p_reverse))}


def evaluate(data):
    records = data["one_sigma_means"]
    a, da = records["hot_before"]
    ap, dap = records["hot_after"]
    b, db = records["cool_before"]
    bp, dbp = records["cool_after_held_out"]
    predicted = b + a - ap
    residual = bp - predicted
    sd = math.hypot(da, dap, db, dbp)
    bound = da + dap + db + dbp
    lo, hi = data["calibration_rows_table2"]
    alpha = 1 - (hi[2]-lo[2])/(hi[0]-lo[0])
    unknown = []
    for signs in product([-1, 1], repeat=6):
        l, r, left_final, right_final, x, y = [
            value + sign * error for (value,error),sign in zip(
                [(lo[0],lo[1]),(hi[0],hi[1]),(lo[2],lo[3]),(hi[2],hi[3]),(a,da),(b,db)], signs)]
        e = 1-(right_final-left_final)/(r-l)
        unknown.append((e, y+e*(x-y), counting(e,x,y)["p_negative"]))
    err_range = lambda i: [min(row[i] for row in unknown), max(row[i] for row in unknown)]
    alt, dalt = data["alternate_hot_after_sbr"]
    alt_residual = bp-(b+a-alt)
    result = {
        "emitter_loss": [a-ap, math.hypot(da,dap)],
        "receiver_gain": [bp-b, math.hypot(dbp,db)],
        "receiver_population_from_emitter_loss": [predicted, math.hypot(da,dap,db)],
        "axial_pair_total_change": residual, "independent_standard_error": sd,
        "standardized_residual": residual/sd,
        "all_one_reported_error_box": [residual-bound, residual+bound],
        "joules_per_MHz_for_loss_gain_residual": [data["h_J_s"]*1e6*i for i in (a-ap,bp-b,residual)],
        "receiver_residual_using_alternate_donor_readout": [alt_residual, math.hypot(da,dalt,db,dbp)],
        "calibrated_exchange_fraction_under_constant_offset": alpha,
        "exchange_fraction_box": err_range(0),
        "passive_receiver_prediction_no_receiver_background": b+alpha*(a-b),
        "receiver_prediction_box": err_range(1),
        "receiver_minus_passive_prediction": bp-(b+alpha*(a-b)),
        "conditional_counting_statistics": counting(alpha,a,b),
        "reverse_probability_corner_sensitivity": err_range(2),
        "zero_count_coverage_condition": "independent protocol repetitions, perfect two-end numbers, model fixed"
    }
    assert 0 < alpha < 1 and abs(residual) < sd
    return result


def same(x,y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same(x[k],y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(same(i,j) for i,j in zip(x,y))
    if isinstance(x,str):
        return x==y
    return math.isclose(x,y,rel_tol=3e-10,abs_tol=2e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    out = evaluate(data)
    path = HERE/"results.json"
    if args.check:
        assert same(out,json.loads(path.read_text(encoding="utf-8")))
        print("3860: four-port means, receiver holdout and signed transfer distribution verified.")
    else:
        path.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
