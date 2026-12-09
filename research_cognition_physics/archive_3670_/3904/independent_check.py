"""Sharp fidelity ceiling when a binary magnon count remains in a classical log."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def calculate(cfg):
    p0 = cfg["fit_dark_probability"]
    p1 = p0 + cfg["fit_click_contrast"]
    p = np.array([[p0, p1], [1-p0, 1-p1]])
    overlap = sum(math.sqrt(a*b) for a,b in p)
    fidelity_limit = (1+overlap)/2
    identity = np.eye(2)
    x = np.array([[0,1],[1,0]])
    phi = np.array([1,0,0,1]) / math.sqrt(2)
    input_state = np.outer(phi, phi)
    projectors = [np.diag([1,0]), np.diag([0,1])]
    outputs, click = [], []
    for dephase in (False, True):
        final_state = np.zeros((4,4))
        rates = []
        for probability in p:
            root = np.diag(np.sqrt(probability))
            maps = [e @ root for e in projectors] if dephase else [root]
            output = np.zeros_like(input_state)
            for op in maps:
                full = np.kron(identity, op)
                output += full @ input_state @ full.T
            final_state += output
            rates.append(np.trace(output))
        fe = float(phi @ final_state @ phi)
        xx = float(np.trace(final_state @ np.kron(x,x)))
        pt = final_state.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
        outputs.append({"entanglement_fidelity": fe, "XX": xx,
                        "minimum_partial_transpose_eigenvalue": float(np.linalg.eigvalsh(pt)[0])})
        click.append(rates)
    assert np.allclose(click[0], click[1])
    assert math.isclose(outputs[0]["entanglement_fidelity"], fidelity_limit)
    assert math.isclose(outputs[1]["entanglement_fidelity"], 0.5)
    assert math.isclose(outputs[0]["XX"], overlap) and abs(outputs[1]["XX"]) < 1e-14
    t, (life, dl) = cfg["presence_detector_time_ns"], cfg["source_magnon_population_lifetime_ns"]
    return {"P_click_if_one_in_the_source_fit": p1,
            "balanced_classification_success": (p1 + 1-p0)/2,
            "classical_output_overlap": overlap,
            "optimal_entanglement_fidelity_with_record": fidelity_limit,
            "optimal_qubit_average_fidelity_with_record": (2*fidelity_limit+1)/3,
            "two_instruments_same_number_statistics": outputs,
            "idle_undriven_population_after_200ns_if_exponential": math.exp(-t/life),
            "idle_sensitivity_from_reported_lifetime_range": [math.exp(-t/(life-dl)),math.exp(-t/(life+dl))]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8")))
    # Eigenvalue round-off can vary between LAPACK implementations.
    for item in result["two_instruments_same_number_statistics"]:
        item.update({key:round(val,12) for key,val in item.items()})
    out=HERE/"independent_results.json"
    if args.check:
        assert result==json.loads(out.read_text(encoding="utf-8"))
    else:
        out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("3904 independent Fe maximum %.8f" % result["optimal_entanglement_fidelity_with_record"])


if __name__ == "__main__":
    main()
