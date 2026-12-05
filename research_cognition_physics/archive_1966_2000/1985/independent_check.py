"""One finite exchange contact, two sign conventions physically tested at one data port."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1., -1.])
N = (I - Z) / 2
WRONG = (I + X) / 2
kron = np.kron


def exp_h(h, time):
    vals, vecs = np.linalg.eigh(h)
    return (vecs * np.exp(-1j * time * vals)) @ vecs.conj().T


def mean(rho, op):
    return float(np.trace(rho @ op).real)


def marginals(rho):
    t = rho.reshape(2, 2, 2, 2)
    return t.trace(axis1=1, axis2=3), t.trace(axis1=0, axis2=2)


def rounded(x):
    return round(float(x), 11)


def contact(g, theta, sign):
    lam = 2 * g * theta / math.sqrt(math.pi**2 - theta**2)
    time = theta / lam
    h0 = g * (sign * kron(X, I) - kron(I, Z))
    v = lam * kron(Z, X)
    rho = kron(I / 2, np.diag([.75, .25]))
    u = exp_h(h0 + v, time)
    final = u @ rho @ u.conj().T
    s, b = marginals(final)
    assert np.linalg.norm(u @ h0 - h0 @ u) < 2e-13
    assert np.linalg.norm(v @ h0 - h0 @ v) > 1e-4
    assert abs(mean(final, v) - mean(rho, v)) < 1e-13
    assert abs(mean(b, N) - (.25 + .25 * math.sin(theta)**2)) < 1e-13
    assert abs(mean(s, WRONG) - (.5 - sign * .25 * math.sin(theta)**2)) < 1e-13
    # A correlated transverse term can conserve H0 at every instant.
    selective = lam / 2 * (kron(Z, X) + sign * kron(Y, Y))
    assert np.linalg.norm(selective @ h0 - h0 @ selective) < 1e-13
    us = exp_h(h0 + selective, time)
    ss, bb = marginals(us @ rho @ us.conj().T)
    assert np.allclose(s, ss) and np.allclose(b, bb)
    return s, b, {
        "lambda_Estar": rounded(lam), "duration_hbar_over_Estar": rounded(time),
        "wrong_at_fixed_positive_X_data_port": rounded(mean(s, WRONG)),
        "B_excited": rounded(mean(b, N)), "B_energy_gain_Estar": rounded(2*g*(mean(b, N)-.25)),
        "work_to_turn_on_fixed_data_port_Estar": rounded(g * mean(s, X)),
        "mean_undressing_work_Estar": rounded(-sign * g * mean(s, X)),
    }


def check_choi(s):
    old = runpy.run_path(str(HERE.parent / "../archive_1930_1965/1935" / "check.py"))
    full = old["gate"](old["Z"], 2, math.pi / 3)
    ids = [old["LABELS"].index((p, r, 1-r, 0)) for p in range(2) for r in range(2)]
    use = full[np.ix_(ids, ids)]
    assert np.allclose(use.conj().T @ use, np.eye(4))
    bell = np.array([1, 0, 0, 1], complex) / math.sqrt(2)
    expected = bell * np.array([np.exp(1j * math.pi / 3), 1, 1, 1])
    target = np.outer(expected, expected.conj())
    joint = kron(np.outer(bell, bell.conj()), s)
    op = kron(I, use)
    out = (op @ joint @ op.conj().T).reshape(4, 2, 4, 2).trace(axis1=1, axis2=3)
    d = np.abs(np.linalg.eigvalsh(out-target)).sum() / 2
    pw = mean(s, WRONG)
    assert abs(mean(out, target) - (1-3*pw/4)) < 2e-13
    assert abs(d - pw*math.sqrt(3)/2) < 2e-13
    return {"entanglement_fidelity": rounded(mean(out, target)), "Bell_trace_distance": rounded(d)}


def compute():
    gap = json.loads((HERE.parent / "1981" / "results.json").read_text(encoding="utf-8"))["retuned_local_gap"]
    g = gap/2
    states = {}
    rows = {}
    for sign, label in ((1, "aligned"), (-1, "opposite")):
        s, b, row = contact(g, math.pi/2, sign)
        row.update(check_choi(s))
        states[label] = s
        rows[label] = row
    initial = kron(I/2, np.diag([.75, .25]))
    cost = kron(WRONG, I) + kron(I, N)
    vals = np.linalg.eigvalsh(initial)[::-1]
    bound = vals @ np.linalg.eigvalsh(cost)
    assert abs(bound-.75) < 1e-13
    theta = math.pi / 4
    _, _, partial = contact(g, theta, 1)
    # Both preparation traces must be indistinguishable by all diagonal-site observations.
    hpos = g*(kron(X,I)-kron(I,Z)) + rows["aligned"]["lambda_Estar"]*kron(Z,X)
    gauge = kron(Z,I)
    hneg = gauge @ hpos @ gauge
    for t in np.linspace(0, rows["aligned"]["duration_hbar_over_Estar"], 33):
        up, um = exp_h(hpos, t), exp_h(hneg, t)
        assert np.allclose(np.diag(up@initial@up.conj().T), np.diag(um@initial@um.conj().T))
    # Joint distribution in the dressed energy basis of input and output.
    work = {m: 0. for m in (-2, 0, 2)}
    for s0 in (-1, 1):
        for sf, prob in ((-1, .75), (1, .25)):
            work[s0-sf] += .5*prob
    assert abs(sum(m*p for m, p in work.items())-.5) < 1e-13
    return {
        "source": "1981 measured retuned gap and 1935 gate(Z,2,pi/3)",
        "gap_Estar": gap, "exchange_g_Estar": g, "full_contact": rows,
        "half_contact": partial, "min_joint_wrong_plus_B_high": rounded(bound),
        "min_unconditional_wrong_on_B_resource": rounded(sum(vals[2:])),
        "full_contact_work_prob_on_site_in_g": {str(m): p for m,p in work.items()},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    out = json.dumps(compute(), ensure_ascii=False, indent=2, sort_keys=True)+"\n"
    dest = HERE / "independent_results.json"
    if args.check:
        assert out == dest.read_text(encoding="utf-8"), "recalculated results differ"
    else:
        dest.write_text(out, encoding="utf-8")
    print(hashlib.sha256(out.encode()).hexdigest()[:12])
