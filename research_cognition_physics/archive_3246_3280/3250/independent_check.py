"""Finite occupation-projector clock. Energies in g, time in hbar/g."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def clock(n, end):
    # Real space: P occupies the first rail in each two-rail cell.
    dim = 2*n
    proj = np.diag(np.tile([1., 0.], n))
    parity = np.kron(np.eye(n), np.array([[1., 1.], [1., -1.]])/np.sqrt(2))
    bare_parity = np.zeros((dim, dim))
    for a in range(1, dim-1, 2):
        bare_parity[a, a+1] = bare_parity[a+1, a] = 1.
    bare_parity[-1, -1] = end
    bare = parity @ bare_parity @ parity.T
    endpoint = parity[:, 0]
    return bare, proj, endpoint


def branch(n, e, end, hold):
    bare, proj, endpoint = clock(n, end)
    dim = len(endpoint)
    values, vectors = np.linalg.eigh(bare+e*proj)
    center = n-1  # n-1 negative dimers at e=0
    f = values[center]
    overlaps = np.abs(vectors.T @ endpoint)**2
    a = np.dot(vectors[:, center], proj @ vectors[:, center])
    delta = f-e/2
    t = e/2
    bound = abs(t)**(2*n)/((1-abs(t))**(2*n-2)*(end-abs(t)))
    assert abs(delta) <= bound+1.e-13
    assert abs(np.linalg.det(bare+e*proj-np.eye(dim)*e/2) - (-t*t)**n) < 2.e-12
    amplitude = np.dot(overlaps, np.exp(-1j*values*hold))
    f_gap = min(f-values[center-1], values[center+1]-f)
    assert f_gap > 0
    bright = 0.5*(1+(np.exp(1j*e*hold/2)*amplitude).real)
    # Compensation phase compares the real clock with a half-speed reference.
    return {"E": e, "f": f, "error_from_half": delta, "rigorous_error_bound": bound,
            "occupancy_df_dE": a, "dressed_branch_gap": f_gap,
            "bare_preparation_branch_probability": overlaps[center],
            "sudden_unconditional_visibility": abs(amplitude),
            "sudden_unconditional_bright_probability": bright,
            "unconditional_partner_Bell_fidelity_after_half_rate_phase_correction": bright,
            "ideal_encoded_phase_error_radians": delta*hold}


def ground_bound(bare, proj, e):
    vals, vecs = np.linalg.eigh(bare+e*proj)
    ppsi = proj @ vecs[:, 0]
    a = np.vdot(vecs[:, 0], ppsi).real
    weights = np.abs(vecs[:, 1:].conj().T @ ppsi)**2
    gaps = vals[1:] - vals[0]
    j = np.linalg.norm(proj @ bare @ (np.eye(len(proj))-proj), ord=2)
    curv = 2*np.sum(weights/gaps)
    var = a*(1-a)
    assert np.isclose(weights.sum(), var) and var > 1.e-10 and j > 0
    first = np.sum(weights*gaps)
    assert first <= j*np.sqrt(var)+1.e-12
    lower = 2*var**1.5/j
    assert curv >= lower*(1-1.e-10)
    return curv/lower


def calculate():
    end, hold = 2., 80.
    cases = {}
    for n in (2, 3, 4, 6):
        cases[f"{2*n}_orbitals"] = [branch(n, e, end, hold) for e in (0.4, 0.8)]
    ground_ratios = []
    rng = np.random.default_rng(3250)
    for dim in (3, 4, 6, 8):
        rank = dim//2
        p = np.diag([1.]*rank+[0.]*(dim-rank))
        for _ in range(8):
            m = rng.normal(size=(dim, dim)) + 1j*rng.normal(size=(dim, dim))
            ground_ratios.append(ground_bound((m+m.conj().T)/2, p, .37))
    two = np.array([[.4, .7], [.7, -.3]])
    equalities = [ground_bound(two, np.diag([1., 0.]), e) for e in (-.6, 0., .9)]
    assert np.allclose(equalities, 1.)
    # Terminal detuning sign leads to mirror clock shifts at positive or negative E.
    for n in (2, 4):
        hpos, p, _ = clock(n, end)
        hneg, _, _ = clock(n, -end)
        e = .8
        fpos = np.linalg.eigvalsh(hpos+e*p)[n-1]
        fneg = np.linalg.eigvalsh(hneg+e*p)[n]
        assert np.isclose(fpos+fneg, e)
    return {"units": "g=1, hbar=1", "end_detuning": end, "hold_time": hold,
            "ground_test": {"seed": 3250, "complex_Hermitian_cases": len(ground_ratios),
                            "min_max_negative_curvature_over_lower_bound": [min(ground_ratios), max(ground_ratios)],
                            "two_site_ratios": equalities},
            "different_chains": cases}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(float(value), 9) if isinstance(value, (float, np.floating)) else value


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    result = rounded(calculate())
    path = HERE/"independent_results.json"
    if args.parse_args().check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("3250 independent results differ")
        print("3250 independent checks passed")
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
