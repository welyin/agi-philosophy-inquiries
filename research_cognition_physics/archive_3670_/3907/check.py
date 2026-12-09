"""Finite Fock readout and leakage-aware qubit fidelity, Reed et al. Table S4."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def summarize(z):
    return {"real": float(z.real), "imag": float(z.imag), "abs": abs(z),
            "phase_deg": math.degrees(cmath.phase(z))}


def table_map(rows):
    # Coordinates are rho00, rho01, rho10, rho11; retain their traces.
    def columns(name):
        states = []
        for row in rows:
            p0, p1, _, re, im, *_ = row[name]
            states.append([p0, complex(re, im), complex(re, -im), p1])
        return np.array(states).T

    source, output = columns("input"), columns("output")
    transfer = np.linalg.solve(source.T, output.T).T
    assert np.allclose(transfer @ source, output)
    fe = np.trace(transfer).real / 4
    a = sum(transfer[i, j].real for i in (0, 3) for j in (0, 3)) / 4
    return {"Fe": float(fe), "A": float(a), "average": float(2*(fe+a)/3),
            "assuming_closed_qubit": float((2*fe+1)/3),
            "input_matrix_condition_2": float(np.linalg.cond(source))}


def evaluate(data):
    cal, rounding = data["population_calibration"], data["rounding"]
    eta = (1-cal["circuit_loss"])*cal["capture"]
    n = cal["thermal_vacuum_output"]
    gain = 1+n
    transmission = eta/gain
    q = 1-transmission
    factor = math.sqrt(eta)/gain**2
    assert 0 < q < 0.5
    rows = data["S4"]
    phase_rows = []
    predictions, outputs, angle_errors = [], [], []
    for row, widths in zip(rows[2:], (rounding["output_phase0_half_widths"],
                                       rounding["output_phasepi2_half_widths"])):
        state = row["input"]
        p0, p1, p2 = state[:3]
        u, v = complex(*state[3:5]), complex(*state[5:7])
        y = complex(*row["output"][3:5])
        pred = factor*(u+math.sqrt(2)*q*v)
        unit = rounding["input_pop_half_unit"]
        tail = max(0., 1-p0-p1-p2+3*unit)
        tail_bound = factor*(math.sqrt(3)*q*q*math.sqrt((p2+unit)*tail)+2*q**3*tail)
        rounded_input = (factor*(1+math.sqrt(2)*q)*math.sqrt(2)
                         *rounding["input_complex_component_half_unit_conservative"])
        pred_rad, y_rad = tail_bound+rounded_input, math.hypot(*widths)
        angle_unc = math.asin(pred_rad/abs(pred))+math.asin(y_rad/abs(y))
        phase_rows.append({"label": row["label"], "predicted_rho01": summarize(pred),
                           "measured_rho01": summarize(y), "difference_norm": abs(y-pred),
                           "unprinted_tail_weight_upper": tail,
                           "unprinted_coherence_upper": tail_bound,
                           "prediction_rounding_and_tail_radius": pred_rad,
                           "table_output_rounding_radius": y_rad,
                           "residual_beyond_table_rounding_and_tail": max(0., abs(y-pred)-pred_rad-y_rad)})
        predictions.append(pred)
        outputs.append(y)
        angle_errors.append(angle_unc)
    relative = cmath.phase((outputs[1]/outputs[0])/(predictions[1]/predictions[0]))
    pv0, pv1 = 1/gain, n/gain**2
    po0, po1 = q/gain, (transmission+q*n)/gain**2
    fe = (pv0+po1+2*factor)/4
    a = (pv0+pv1+po0+po1)/4
    result = {"eta": eta, "N": n, "q": q, "coherence_transfer_01": factor,
              "two_real_phase_holdouts": phase_rows,
              "predicted_relative_phase_deg": math.degrees(cmath.phase(predictions[1]/predictions[0])),
              "measured_relative_phase_deg": math.degrees(cmath.phase(outputs[1]/outputs[0])),
              "phase_mismatch_after_common_rephasing_deg": math.degrees(relative),
              "relative_phase_rounding_and_tail_upper_deg": math.degrees(sum(angle_errors)),
              "relative_phase_gap_after_table_rounding_deg": math.degrees(max(0., abs(relative)-sum(angle_errors))),
              "Gaussian_channel": {"P0_given0": pv0, "P1_given0": pv1, "P0_given1": po0,
                                   "P1_given1": po1, "Fe": fe, "A": a, "average": 2*(fe+a)/3,
                                   "average_if_completely_dephased": 2*((pv0+po1)/4+a)/3,
                                   "mean_qubit_survival": 2*a},
              "S4_printed_linear_reconstruction": table_map(rows)}
    assert round(result["Gaussian_channel"]["average"], 2) == data["reported_model_fidelity"]
    lo, hi = data["reported_average_fidelity_90_percent"]
    assert lo < result["S4_printed_linear_reconstruction"]["average"] < hi
    assert result["relative_phase_gap_after_table_rounding_deg"] > 5
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    if args.source:
        assert hashlib.sha256(args.source.read_bytes()).hexdigest() == data["author_pdf_sha256"]
    result = evaluate(data)
    path = HERE/"results.json"
    if args.check:
        def compare(a, b):
            if isinstance(a, dict):
                return a.keys()==b.keys() and all(compare(a[k], b[k]) for k in a)
            if isinstance(a, list):
                return len(a)==len(b) and all(compare(x, y) for x,y in zip(a,b))
            if isinstance(a, float):
                return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-13)
            return a==b
        assert compare(result, json.loads(path.read_text(encoding="utf-8")))
        print("3907 checked")
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__=="__main__":
    main()
