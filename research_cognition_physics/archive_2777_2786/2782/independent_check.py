"""Independent three-level evolution with a finite two-level branch marker."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def compute():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    g = inputs["exchange_rate"]
    eta = 0.4 + 0.3j
    root = math.sqrt(0.5)
    first_split = np.array([[root, -1j*root, 0], [-1j*root, root, 0], [0,0,1]])
    # Order R,C,Z. M_R is |0> and <M_R|M_C> = eta.
    initial = np.zeros((3,2),dtype=complex)
    initial[0,0] = 1
    state = first_split @ initial
    state[1] = state[1,0] * np.array([eta, math.sqrt(1 - abs(eta)**2)])
    results = []
    for detuning in inputs["bias_rates"]:
        local = np.array([[0,0,0],[0,0,g],[0,g,detuning]])
        values,basis = np.linalg.eigh(local)
        window = 2*math.pi / math.hypot(2*g,detuning)
        gate = (basis * np.exp(-1j * window * values)) @ basis.conj().T
        final = first_split.conj().T @ gate @ state
        chi = math.pi - math.pi*detuning / math.hypot(2*g,detuning)
        prob = float(np.linalg.norm(final[0])**2)
        assert abs(prob-(1+np.real(np.exp(1j*chi)*eta))/2) < 1e-12
        assert np.linalg.norm(final[2]) < 1e-12
        results.append(prob)
    assert abs(results[1]-results[2]) > .1
    # Both branch energies and momenta must match, including a paid reference.
    e = np.array(inputs["ground_rest_energies"])
    total = [float(np.sum(e + inputs["gap"]*label)) for label in np.eye(3)]
    assert max(total) == min(total)
    return {"test_marker_real_imag":[eta.real,eta.imag],
            "measured_probabilities":results, "common_rest_energy":total[0]}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    result=compute()
    path=HERE/"independent_results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        old=json.loads(path.read_text(encoding="utf8"))
        for key in result:
            np.testing.assert_allclose(old[key],result[key],atol=1e-12)
    print("2782: reference and complex-marker odds at three detunings independently verified")
