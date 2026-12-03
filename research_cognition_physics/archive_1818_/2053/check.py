"""Local effects on a four-leaf code, sharp cut bounds and a radar-area holdout."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)


def rounded(x):
    return round(float(x), 10)


def hermitian_basis(d):
    eye = np.eye(d)
    out = [np.outer(x, x) for x in eye]
    for i, j in itertools.combinations(range(d), 2):
        a = np.outer(eye[i], eye[j])
        out.extend([(a + a.T)/math.sqrt(2), 1j*(a - a.T)/math.sqrt(2)])
    return np.array(out)


def coordinates(mat, basis):
    return np.einsum("aij,ij->a", basis.conj(), mat).real


def physical_cuts(old):
    b3, b4 = hermitian_basis(3), hermitian_basis(4)
    tags = old["local_basis"]()
    tags[0] *= 2  # Physical even-occupation projector, including both charges.
    superops, even_effects = [], []
    for k, addresses in enumerate(CFG["cuts_one_based"]):
        keep = tuple(i-1 for i in addresses)
        comp = tuple(i for i in range(4) if i not in keep)
        ops = []
        for side in (keep, comp):
            v = old["split"](side)
            def lift(o):
                return np.einsum("alk,ab,bli->ki", v.conj(), o, v)
            rows = np.array([coordinates(lift(o), b3) for o in tags])
            close(rows @ rows.T, np.eye(3))
            op = rows.T @ rows
            # Test all sixteen independent local Hermitian matrix entries.
            lifted = np.array([coordinates(lift(o), b3) for o in b4])
            close(lifted @ op, lifted)
            assert np.linalg.matrix_rank(lifted, tol=1e-10) == 3
            ops.append(op)
            if side == keep:
                even_effects.append(lift(tags[0]).real)
                close(even_effects[-1], np.diag(np.eye(3)[k]))
        close(ops[0], ops[1])
        superops.append(ops[0])
    return b3, superops, even_effects


def sharp_bounds(b3, ps):
    eye = np.eye(9)
    ident = coordinates(np.eye(3)/math.sqrt(3), b3)
    scalar = np.outer(ident, ident)
    for a, b in itertools.combinations(ps, 2):
        assert np.linalg.matrix_rank(np.vstack([eye-a, eye-b]), tol=1e-10) == 8
        close(np.max(np.linalg.eigvalsh((a+b)/2-scalar)), 3/4)
    spectrum = np.linalg.eigvalsh(sum(ps)/3-scalar)
    close(spectrum, [0]*4+[1/3]*3+[.5]*2)
    # Traceless diagonal component has the three L_i coefficients (1,-1,0).
    x = math.sqrt(2/3)*np.diag([1.,-1.,0.])
    x[0,1] = x[1,0] = 1/math.sqrt(2)
    effect = np.eye(3)/2 + x/(2*math.sqrt(7/6))
    close(np.linalg.eigvalsh(effect), [0,.5,1])
    centered = coordinates(effect-np.eye(3)/2, b3)
    weights = [np.linalg.norm(centered - p@centered)**2 for p in ps]
    close(weights, [2/7]*3)
    close(weights/np.dot(centered, centered), [4/7]*3)
    pair = coordinates(np.diag([1,-1,0])/math.sqrt(2), b3)
    close([np.linalg.norm(pair-p@pair)**2 for p in ps], [.25,.25,1])
    tomography = list(np.eye(3, dtype=complex))
    for i,j in itertools.combinations(range(3),2):
        for phase in (1, -1j):
            tomography.append((np.eye(3)[i] + phase*np.eye(3)[j])/math.sqrt(2))
    rows = [coordinates(np.outer(v, v.conj()), b3) for v in tomography]
    assert np.linalg.matrix_rank(rows) == 9
    return {"pair_intersection_real_dimension": 1,
            "three_cut_average_traceless_spectrum_multiplicities": {"0":3,"1/3":3,"1/2":2},
            "sharp_squared_worst_residual_over_traceless_norm_squared": {
                "two": "1/4", "three": "4/7"},
            "three_cut_saturating_binary_effect_spectrum": [0,.5,1],
            "three_squared_absolute_HS_residuals_for_that_effect": ["2/7"]*3,
            "nine_preparation_to_HS_error_factor_bound": rounded(math.sqrt(51))}


def material_test(old, evens):
    geom = runpy.run_path(str(HERE / CFG["survey"]))
    s, faces, six, _, _ = geom["reconstruction"](np.array(geom["SPEC"]["survey_vertices"], float))
    close(s, 13+math.sqrt(61))
    close(six, 2*(s-faces))
    close(np.mean(six), 1.5*s)
    rx = json.loads((HERE/CFG["receiver"]).read_bytes())
    assert rx["gap_in_original_e"] == 2
    cut1, cut2 = evens[0], np.eye(3)-evens[1]
    # Real preparation of B and C from A uses a single site transposition.
    code = old["CODE"]
    close(old["swap_matrix"](1,2) @ code[:,0], code[:,1])
    close(old["swap_matrix"](1,3) @ code[:,0], code[:,2])
    states = [np.outer(v,v) for v in np.eye(3)]
    activation = [[rounded(np.trace(o @ rho)) for rho in states] for o in (cut1,cut2)]
    close(activation, [[1,0,0], [1,0,1]])
    # Check indistinguishability for *all* local measurements before selecting a meter.
    for keep, i, j in [((0,1), 1, 2), ((0,2), 0, 2), ((0,3), 0, 1)]:
        v = old["split"](keep)
        close(old["marginal"](v, states[i]), old["marginal"](v, states[j]))
    area = [[rounded(s*(1+p/2)) for p in row] for row in activation]
    err = CFG["mean_area_error_per_setting_L0_squared"]
    return {"training_and_blind_order": list(CFG["training"])+[CFG["blind_preparation"]],
            "activation_rows_for_cuts_12_and_13": activation,
            "terminal_survey_area_if_unpaid_or_each_of_four_paid_seams": [rounded(a) for a in [s,*six]],
            "mean_area_rows_L0_squared": area,
            "blind_cut13_minus_cut12_mean_area": rounded(s/2),
            "blind_minimum_with_per_row_mean_error": rounded(s/2-2*err),
            "internal_energy_increment_on_accept_in_original_e": rx["gap_in_original_e"]}


def calculate():
    old = runpy.run_path(str(HERE / CFG["four_leaf_model"]))
    b3, ps, evens = physical_cuts(old)
    return {"round": CFG["round"], "norms":sharp_bounds(b3, ps),
            "two_training_sources_one_holdout": material_test(old, evens)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    body = (json.dumps(calculate(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        assert json.loads(path.read_bytes()) == json.loads(body)
    else:
        path.write_bytes(body)
    print(hashlib.sha256(body).hexdigest()[:12])
