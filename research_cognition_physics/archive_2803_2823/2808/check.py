"""Exact native source bounds and a two-outcome paid pointer."""
from collections import defaultdict
from pathlib import Path
import json
import math
import numpy as np

OUTPUT = "results.json"


def run():
    folder = Path(__file__).resolve().parent
    settings = json.loads((folder / "inputs.json").read_text(encoding="utf8"))
    prior = json.loads((folder/settings["thermal_history"]).read_text(encoding="utf8"))
    p_hist = [case["flag"] for case in prior["cases"]]
    catalogue = {}
    for b in range(1, 7):
        for n in range(3, 2*b+4):
            classes = defaultdict(list)
            for charge in range(-b, b+1):
                for anchor in (-1, 0, 1):
                    classes[charge % n, anchor % n].append(charge * anchor)
            err = max((max(v)-min(v))/2 for v in classes.values())
            assert 2*err == n*((2*b)//n)
            catalogue[f"{b}:{n}"] = err
    theta = math.pi/3
    h = np.array([[1,1],[1,-1]],complex)/math.sqrt(2)
    probs = []
    for p in p_hist:
        rho = h @ np.diag([1-p,p]) @ h
        values = []
        for source in (-1, 2):
            phase = theta*(source+1)
            phase_gate = np.diag([np.exp(-.5j*phase),np.exp(.5j*phase)])
            out = h @ phase_gate @ rho @ phase_gate.conj().T @ h
            values.append(round(float(out[0,0].real),12))
        assert abs(values[0]-values[1]-(1-2*p)) < 2e-12
        probs.append(values)
    lower = min(v[0]-v[1] for v in probs)-2*settings["calibration_error_each"]
    assert lower > .501
    diagonal_energy = [settings["U"]*(q*q+1)+settings["kappa"]*q for q in (-1,2)]
    return {"minimax_source_error":catalogue,"ramsey_output_plus_by_history":probs,
            "contrast_after_two_calibration_errors":round(lower,12),
            "initial_electric_energies":diagonal_energy}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run()
    target = Path(__file__).with_name(OUTPUT)
    if args.write:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    else:
        assert json.loads(target.read_text(encoding="utf8")) == result
    print("PASS", OUTPUT)
