"""Two actual units of path occupancy on successive square faces, one charge pair."""
import argparse
import hashlib
from itertools import product
import json
from math import exp, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STATES = list(product((-1, 1), repeat=2))
OBS = np.array(STATES, dtype=float)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def physical_edges():
    segments = []
    for k in range(2):
        a = (k, k)
        z = (k+1, k+1)
        for corner in ((k, k+1), (k+1, k)):
            segments.extend([(a, corner), (corner, z)])
    return segments


def balance(flow, edges):
    div = {}
    for (i, j), value in zip(edges, flow):
        div[i] = div.get(i, 0)+value
        div[j] = div.get(j, 0)-value
    return {site:v for site, v in div.items() if v}


def field(state):
    return [int(arm == (s > 0)) for s in state for arm in range(2) for _ in range(2)]


def verify_real_strokes():
    edges = physical_edges()
    old_charge = {(0, 0):1, (2, 2):-1}
    joint = (1, 1)
    for state in STATES:
        baseline = field(state)
        assert balance(baseline, edges) == old_charge
        assert sum(n*n for n in baseline) == 4
        for face in (0, 1):
            relative = baseline[4*face:4*face+4]
            vacant = [4*face+j for j, v in enumerate(relative) if not v]
            used = [4*face+j for j, v in enumerate(relative) if v]
            # From the common junction first travel backwards on face 0, forwards on face 1.
            steps = vacant[::-1]+used if face == 0 else vacant+used[::-1]
            sign = 1 if face == 0 else -1
            charged = joint
            n = baseline.copy()
            costs = []
            for j in steps:
                u, v = edges[j]
                assert charged in (u, v)
                goes_forward = charged == u
                charged = v if goes_forward else u
                n[j] -= sign*(1 if goes_forward else -1)
                budget = dict(old_charge)
                budget[joint] = budget.get(joint, 0)-sign
                budget[charged] = budget.get(charged, 0)+sign
                assert balance(n, edges) == {k:v for k, v in budget.items() if v}
                costs.append(sum(z*z for z in n)-4)
                assert max(map(abs, n)) <= 1
            switched = list(state)
            switched[face] *= -1
            assert charged == joint and n == field(switched) and costs == [1, 2, 1, 0]
    return {"settled_field_energy_over_K":2, "extra_field_energy_over_half_K":[1, 2, 1, 0],
            "peak_loan_over_K":1, "hops_per_completed_flip":4}


def clocked_model(sign):
    gen = np.zeros((4, 4))
    for i, (x, y) in enumerate(STATES):
        gen[i, STATES.index((-x, y))] = 1 + y/2
        gen[i, STATES.index((x, -y))] = 1 + sign*x/2
        gen[i, i] = -sum(gen[i])
    close(gen, gen.T)
    close(gen.sum(axis=1), np.zeros(4))
    close(OBS.T @ (-gen) @ OBS/4, 2*np.eye(2))
    close(OBS.T @ (gen @ gen) @ OBS/4, [[5, sign], [sign, 5]])
    vals, vecs = np.linalg.eigh(-gen)
    samples = {}
    for t in (.5, 1., 1.5):
        heat = (vecs*np.exp(-vals*t)) @ vecs.T
        cov = OBS.T @ heat @ OBS/4
        q = sqrt(3)
        bright = ((1+1/q)*exp(-(3-q)*t)+(1-1/q)*exp(-(3+q)*t))/2
        blind = exp(-2*t)
        target = (bright+blind)/2
        cross = sign*(bright-blind)/2
        close(cov, [[target, cross], [cross, target]])
        close((cov[0, 0]-blind)*(cov[1, 1]-blind), cov[0, 1]**2)
        samples[str(t)] = {"local_autocorrelation":round(target, 11),
                           "between_stations":round(cross, 11)}
    # Each tick is a physical, finite-time serial contact.
    tick = np.eye(4)+gen/4
    assert np.min(tick) >= 0
    close(tick.sum(axis=1), np.ones(4))
    for steps, diag, off in [(1, .5, 0), (2, 5/16, sign/16)]:
        trans = np.linalg.matrix_power(tick, steps)
        close(OBS.T @ trans @ OBS/4, [[diag, off], [off, diag]])
    left_up = (OBS[:, 0] == 1).astype(float)/2
    p = left_up @ trans @ (OBS[:, 1] == 1)
    close(p, (16+sign)/32)
    return {"continuous_in_rate_units":samples, "complete_ticks":2,
            "far_up_given_near_up":float(p), "all_pairs_both_up":float(p/2)}


def evaluate():
    roles = json.loads((HERE.parent/"../archive_1893_1929/1915"/"inputs.json").read_text(encoding="utf8"))
    assert roles["additional_matter_dictionary"]["C"]["charge_per_y_sign"] == 1
    return {"physical":verify_real_strokes(), "same_orientation":clocked_model(1),
            "reversed_kinetic_contact":clocked_model(-1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    raw = json.dumps(evaluate(), indent=2, sort_keys=True) + "\n"
    dest = HERE/"independent_results.json"
    if checking:
        if raw != dest.read_text(encoding="utf8"):
            raise SystemExit("independent result mismatch")
    else:
        dest.write_text(raw, encoding="utf8")
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
