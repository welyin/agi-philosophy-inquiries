"""Independent vertex-force/metric calculation and conditional Gaussian momentum readout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
POSITIONS = np.array([[0., 0.], [3., 0.], [0., 4.]])
ENDS = ((0, 1), (0, 2), (1, 2))
T = np.diag([1., -1.])
S = np.array([[0., 1.], [1., 0.]])
H = (T + S) / math.sqrt(2)


def from_nodes(slopes):
    impulses = np.zeros_like(POSITIONS)
    for (i, j), slope in zip(ENDS, slopes):
        edge = POSITIONS[j] - POSITIONS[i]
        single = slope * edge / np.linalg.norm(edge)
        impulses[i] -= single
        impulses[j] += single
    tensor = POSITIONS.T @ impulses
    assert np.max(abs(impulses.sum(axis=0))) < 1e-13
    assert np.max(abs(tensor-tensor.T)) < 1e-13
    assert np.max(abs((POSITIONS + [7., -4.]).T @ impulses - tensor)) < 1e-13
    return impulses, tensor


def geometric_phase(slopes, generator, strain):
    values, vecs = np.linalg.eigh(generator)
    stretch = (vecs*np.exp(strain*values)) @ vecs.T
    # Isometry-edge definition. Subtract phases per leg before combining them.
    return sum(k*(np.linalg.norm(stretch@(POSITIONS[j]-POSITIONS[i]))
                  - np.linalg.norm(POSITIONS[j]-POSITIONS[i]))
               for (i, j), k in zip(ENDS, slopes))


def gaussian_tag(slopes, time, old, dim):
    # Tensor-product quadrature over each actuator momentum, retaining its sign.
    nodes, weights = np.polynomial.hermite.hermgauss(dim)
    z = np.stack(np.meshgrid(*([nodes]*3), indexing="ij"), axis=-1)*math.sqrt(2)
    w = np.einsum("i,j,k->ijk", weights, weights, weights) / math.pi**1.5
    p = np.array([5., 0., 0.]) + 25*z
    inertia = 2.e10
    kinetic_shift = (p @ slopes + slopes@slopes/2)/inertia
    detuning = old["bare_detuning_over_mass"]
    finite_square = np.sinc(time*(detuning + kinetic_shift)/(2*math.pi))**2
    weight = w*finite_square
    base_square = np.sinc(8*detuning/(2*math.pi))**2
    rate = old["registered_inclusive_rate_fixed_gate"]*(time/8)**2*weight.sum()/base_square
    signed = np.einsum("ijk,ijkp->p", weight, np.sin(z+slopes/25))/weight.sum()
    return float(rate), signed


def run():
    old = json.loads((ROOT / "archive_2897_2914/2897/results.json").read_text(encoding="utf-8"))
    scopes = {}
    for name, k in (("all_three", .75), ("inverted_third", -.75)):
        slopes = np.array([1., -.5, k])
        impulses, stress = from_nodes(slopes)
        coefficients = [np.sum(stress*g) for g in (T, S, H)]
        for direct, g in zip(coefficients, (T, S, H)):
            step = 2.e-5
            d1 = (geometric_phase(slopes, g, step)-geometric_phase(slopes, g, -step))/(2*step)
            assert abs(d1-direct) < 5e-8
        phases = [geometric_phase(slopes, H, u) for u in (-.04,.04)]
        tag = []
        for time in (4., 7.5, 8.):
            rate, yes = gaussian_tag(slopes, time, old, 18)
            rate2, repeat = gaussian_tag(slopes, time, old, 24)
            assert abs(rate/rate2-1) < 1e-12 and np.max(abs(yes-repeat)) < 2e-12
            tag.append([time, rate, *yes.tolist()])
        scopes[name] = {
            "three_end_impulses_per_unselected_net_pair": impulses.tolist(),
            "volume_pressure_tensor_per_pair_rate": stress.tolist(),
            "direction_slope_T_S_H": coefficients,
            "bypass_phase_for_H_minus_plus_0.04": phases,
            "tag_at_time_probability_three_conditional_sine_means": tag}
    a = scopes["all_three"]
    b = scopes["inverted_third"]
    assert abs(a["direction_slope_T_S_H"][2] - 7/(20*math.sqrt(2))) < 1e-13
    assert abs(b["direction_slope_T_S_H"][2] - 193/(20*math.sqrt(2))) < 1e-13
    for lhs,rhs in zip(a["tag_at_time_probability_three_conditional_sine_means"],
                       b["tag_at_time_probability_three_conditional_sine_means"]):
        assert abs(lhs[1]/rhs[1] - 1) < 2e-13
        assert max(abs(lhs[j]-rhs[j]) for j in (2,3)) < 2e-13
        assert abs(lhs[4]+rhs[4]) < 2e-13
    # Maximum absolute error in b_H from three independently bounded k_i.
    pulls = [np.linalg.norm(POSITIONS[j]-POSITIONS[i]) for i,j in ENDS]
    lipschitz = sum(abs((POSITIONS[j]-POSITIONS[i]) @ H @
                    (POSITIONS[j]-POSITIONS[i]))/l for (i,j),l in zip(ENDS,pulls))
    a["uniform_slope_error_gain_on_b_H"] = lipschitz
    return scopes


def compatible(lhs, rhs):
    if isinstance(lhs, dict):
        return lhs.keys() == rhs.keys() and all(compatible(lhs[k], rhs[k]) for k in lhs)
    if isinstance(lhs, list):
        return len(lhs) == len(rhs) and all(compatible(a,b) for a,b in zip(lhs,rhs))
    return math.isclose(lhs,rhs,rel_tol=1e-10,abs_tol=1e-40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    saved = HERE / "independent_results.json"
    result = run()
    if checking:
        assert compatible(result, json.loads(saved.read_text(encoding="utf-8")))
        print("2915 independent force, optical phase and partner-compatible tag check OK")
    else:
        saved.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
