"""Energy-diagonal reciprocity and a time-resolved spin experiment."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
Y = np.array([[0, -1j], [1j, 0]])
KRAMERS = np.kron(np.eye(2), Y)


def scatter(energy, plus_delay, minus_delay):
    direct = np.diag(np.exp(1j * energy * np.array([plus_delay, minus_delay])))
    reverse = Y @ direct.T @ Y
    zero = np.zeros((2, 2))
    return np.block([[zero, reverse], [direct, zero]])


def two_mode(r):
    first = np.array([np.sqrt(r), np.sqrt(1-r)])
    second = np.array([np.sqrt(r), -np.sqrt(1-r)])
    p = np.outer(first, first)
    q = np.outer(second, second)
    values, vectors = np.linalg.eigh(p-q)
    positive = vectors[:, -1]
    plus, minus = [float(positive @ rho @ positive) for rho in (p, q)]
    visibility = abs(np.vdot(first, second))
    d = 0.5 * np.abs(values).sum()
    assert abs(d - 2*np.sqrt(r*(1-r))) < 1e-12
    assert abs((plus + minus)/2 - 0.5) < 1e-12
    theta = (np.arange(32768) + 0.5) * 2*np.pi/32768
    amplitudes = np.exp(1j*theta)
    intensities = [abs(v[0] + v[1]*amplitudes)**2 for v in [first, second]]
    gate = np.cos(theta)>0
    accepted = [np.mean(gate*i) for i in intensities]
    timing_contrast = float((accepted[0]-accepted[1])/sum(accepted))
    exact = float(4*np.sqrt(r*(1-r))/np.pi)
    assert abs(timing_contrast-exact) < 1e-8
    return {
        "input_energy_1_probability":r,
        "arrival_modes_overlap":round(float(visibility),11),
        "best_selection_probability_times_abs_polarization":round(float(d/2),11),
        "best_symmetric_mode_sorter_acceptance":0.5,
        "best_symmetric_mode_sorter_conditional_polarization":round(float((plus-minus)/(plus+minus)),11),
        "clock_sign_of_cosine_gate_conditional_polarization":round(exact,11),
        "all_temporal_modes_integrated_polarization":0,
        "return_old_Bell_partner_if_temporal_modes_traced":round(float((1+visibility)/2),11)
    }


def run():
    for energy in [0.31, 6.3, 16.09]:
        mat = scatter(energy, 2.0, 3.0)
        assert np.allclose(np.eye(4), mat.conj().T @ mat)
        assert np.allclose(mat, KRAMERS @ mat.T @ KRAMERS)
        t = mat[2:, :2]
        assert np.allclose(t @ (np.eye(2)/2) @ t.conj().T, np.eye(2)/2)
    return {"round":2540,"stationary_two_port_unitarity_and_reciprocity":"verified at three energies; algebra holds for every energy","units":"hbar=1; calibrated delay difference 1, positive energy separation pi","frequency_modes":[two_mode(.5),two_mode(.25)],"gaussian_arrival_gate_polarization_for_delay_four_intensity_sd":round(math.erf(4/(2*math.sqrt(2))),11)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run()
    body = (json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8-sig")) != result:
            raise SystemExit("independent check failed")
    else:
        path.write_bytes(body)
    print("2540 independent",hashlib.sha256(body).hexdigest()[:12])
