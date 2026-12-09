"""Colour-resolved propagation and number-conserving return with two old partners."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
T0 = np.diag([1j, -1j, 1.0])
T1 = np.diag([1.0, -1j, 1j])


def scalar_rings(flag):
    second = (T0, T1)[flag]
    hs = []
    for colour in range(3):
        h = np.zeros((5, 5), complex)
        for i, j, phase in [(0, 1, 1), (1, 2, 1), (2, 0, T0[colour, colour]),
                            (0, 3, 1), (3, 4, 1), (4, 0, second[colour, colour])]:
            h[j, i] = -phase
            h[i, j] = -phase.conjugate()
        hs.append(h)
    return hs


def propagate(h, duration):
    # Exponential of a centred operator, via repeated polynomial steps.
    bound = np.max(np.sum(np.abs(h), axis=1))
    steps = int(math.ceil(duration * bound / 0.90))
    step = h * (-1j * duration / steps)
    state = np.zeros(len(h), dtype=complex)
    state[0] = 1
    for _ in range(steps):
        term = state.copy()
        for k in range(1, 18):
            term = (step @ term) / k
            state += term
    tail = math.exp(0.90) * 0.90**18 / math.factorial(18)
    assert steps * tail < 1e-12
    assert abs(np.vdot(state, state) - 1) < 1e-11
    return state


def outputs(three_cost=None):
    out = []
    for flag in (0, 1):
        rings = scalar_rings(flag)
        if three_cost is None:
            # Each row carries a distinguishable old partner state.
            state = np.array([propagate(h, 3.0) for h in rings]) / math.sqrt(3)
        else:
            eye = np.eye(5)
            separated = np.array([int(i != j) + int(j != k) + int(i != k)
                                  for i in range(5) for j in range(5) for k in range(5)])
            h = (np.kron(np.kron(rings[0], eye), eye) + np.kron(np.kron(eye, rings[1]), eye)
                 + np.kron(np.kron(eye, eye), rings[2]) + np.diag(three_cost * separated))
            # Constant common to both arms; restore it when comparing a static arm.
            centre = 1.5 * three_cost
            state = np.exp(-36j * centre) * propagate(h - centre * np.eye(125), 36.0)
        out.append(state)
    return out


def coordinates(z):
    return [float(z.real), float(z.imag)]


def write_read(psi0, psi1, angle, phase):
    c, s = math.cos(angle), math.sin(angle)
    phase_factor = np.exp(1j * phase)
    # Rows are S, R, D for the unique history excitation.
    exchange = np.array([[c, -1j*s, 0], [-1j*s, c, 0], [0, 0, 1]])
    n = psi0.size
    states = np.zeros((3, 2, n), complex)
    states[0, 0] = c * psi0.ravel() / math.sqrt(2)
    states[1, 0] = -1j*s * phase_factor * psi1.ravel() / math.sqrt(2)
    states[2, 1] = psi0.ravel() / math.sqrt(2)
    # Inverse exchange applied on the S,R,D Hilbert space; old history partner unacted on.
    final = np.einsum("ab,bpk->apk", exchange.conj().T, states)
    route_counts = (np.abs(final)**2).sum(axis=(1, 2))
    overlap = np.vdot(psi0, psi1)
    response = 2 * np.vdot(final[2, 1], final[0, 0])
    rho_p = np.einsum("apk,aqk->pq", final, final.conj())
    np.testing.assert_allclose(rho_p, np.eye(2)/2, atol=2e-12)
    np.testing.assert_allclose(response, c*c+s*s*phase_factor*overlap, atol=2e-12)
    np.testing.assert_allclose(route_counts[1], c*c*s*s*(1-(phase_factor*overlap).real), atol=2e-12)
    assert abs(route_counts.sum()-1) < 2e-12
    return {"S_R_D_counts_with_history_partner": route_counts.tolist(),
            "S_return_conditional_on_original_arrival": 2*float(route_counts[0]),
            "X_SD_times_X_partner": float(response.real), "interference_quadratures": coordinates(response),
            "X_SD_times_X_partner_after_permanent_R_copy": c*c}


def calculate():
    archived = json.loads((HERE.parent / "2997" / "independent_results.json").read_text(encoding="utf-8"))
    rows = {}
    for label, u in [("one", None), ("three_U8", 8), ("three_U12", 12)]:
        psi0, psi1 = outputs(u)
        if u is not None:
            old = archived[f"U{u}_angle_pi_0.5"]
            for key, psi in [("base", psi0), ("after", psi1)]:
                np.testing.assert_allclose(abs(psi[0])**2, old[key]["clump_return_and_any_clump"]["36.0"][0],
                                           atol=2e-11)
        overlap = np.vdot(psi0, psi1)
        rows[label] = {"overlap": coordinates(overlap), "overlap_modulus": abs(overlap), "angle_settings": {}}
        if u is None:
            rows[label]["one_conditional_root_amplitudes"] = [coordinates(sum(psi[:, 0])/math.sqrt(3))
                                                               for psi in (psi0, psi1)]
        for a, an in [(math.pi/3, "pi_over_3"), (math.pi/6, "pi_over_6")]:
            c, s = math.cos(a), math.sin(a)
            phase_rows = {k: write_read(psi0, psi1, a, x)
                          for k, x in [("0", 0.), ("pi/2", math.pi/2), ("pi", math.pi)]}
            rows[label]["angle_settings"][an] = {
                "phase_readings": phase_rows,
                "min_any_phase_R_if_history_arrived": 2*c*c*s*s*(1-abs(overlap)),
                "witness_0_minus_pi": phase_rows["0"]["X_SD_times_X_partner"] -
                                      phase_rows["pi"]["X_SD_times_X_partner"]}
    pairs = {}
    for p in (0.25, 0.75):
        weights = [1-p, p]
        local = np.array([1, 0, 1])/math.sqrt(2)
        probs = np.zeros(2)
        for i, fwd in enumerate([T0,T1]):
            for j, back in enumerate([T0,T1]):
                net = back.conj().T @ fwd
                probs += weights[i]*weights[j]*np.array([abs(np.vdot(local, net@local))**2,
                                                        abs(np.trace(net)/3)**2])
        np.testing.assert_allclose(probs, [5/8, 2/3])
        pairs[str(p)] = {"one_shared_flag_or_one_fixed_classical_draw": [1,1],
                         "two_independent_flags_local_and_entangled_survival": probs.tolist()}
    eta = 0.01
    n = math.ceil(math.log(2*12/eta)/(2*0.01**2)*4)  # signed variables in [-1,1]
    return {"experiments": rows, "two_pass_seam": pairs,
            "illustrative_signed_witness_sampling": {"settings": 12, "simultaneous_failure": eta,
                "per_expectation_halfwidth": 0.01, "independent_shots_per_setting": n}}


def equivalent(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=3e-11, abs_tol=8e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    filename = HERE / "independent_results.json"
    if args.write:
        filename.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True)+"\n", encoding="utf-8")
    elif not equivalent(result, json.loads(filename.read_text(encoding="utf-8"))):
        raise SystemExit("independent reproduction differed")
    else:
        print("2998 independent finite-reference checks passed")
