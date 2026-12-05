"""Two actual four-contact orders with identical net mechanical kick."""
import argparse
import hashlib
import json
from math import pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def histories(order, a=-1):
    # Both material rotors, a transported spin and a compensation store at B0=g.
    m = [a,-a]
    spin = 1
    seq = [(*m,spin,20)]*5  # Original routes 0 through 4.
    for name in order:
        m["AB".index(name)] += spin
        spin = -spin
        seq.append((*m,spin,20 + 2*a*a - m[0]**2-m[1]**2))
    assert seq[-1] == seq[0]
    assert all(v[0]+v[1]+v[2]/2 == 0.5 for v in seq)
    assert all(v[0]**2+v[1]**2+v[3] == 2*a*a+20 for v in seq)
    return seq


def operation(seq, b_a, b_b):
    # Before changing I, the bank still pays B0=1 on each elementary kick.
    base = seq[0]
    v = [b_a*(a*a-base[0]**2)+b_b*(b*b-base[1]**2)+w-base[3]
         for a,b,spin,w in seq]
    return np.diag(v)+np.diag(np.ones(8),1)+np.diag(np.ones(8),-1)


def read_end(h, t):
    eigen, columns = np.linalg.eigh(h)
    u = (columns*np.exp(-1j*eigen*t))@columns.T
    return round(float(abs(u[8,0])**2),11)


def evaluate():
    orders = {order:histories(order) for order in ["AABB","ABBA"]}
    initial = [operation(seq,1,1) for seq in orders.values()]
    assert np.array_equal(*initial)
    after = [operation(seq,2,1) for seq in orders.values()]
    first_beta = None
    deltas = []
    for k in range(6):
        delta = int(round((np.linalg.matrix_power(after[1],k) -
                           np.linalg.matrix_power(after[0],k))[4,4]))
        deltas.append(delta)
        if delta and first_beta is None:
            first_beta = k
    assert first_beta == 5 and deltas[-1] == -1
    assert np.max(abs(np.linalg.eigvalsh(after[0])-np.linalg.eigvalsh(after[1]))) > 0.1
    # Full ordered pulse acting on any sufficiently far from an inventory wall,
    # not its finite-time autonomous 9-site implementation.
    for a in range(-2,3):
        for order in orders:
            seq = histories(order,a)
            assert min(s[3] for s in seq) >= 0
            for angle in np.arange(5)*2*pi/5:
                assert abs(np.exp(1j*(seq[-1][0]-a)*angle)-1)<1e-14
    return {"reference_inertia_with_B0_equal_g":read_end(initial[0],5),
            "blind_free_evolution_time_g_t_over_hbar":5,
            "masses_changed_to_B_A_2_B0_B_B_1_B0_and_same_old_bank":{
                order:{"joint_histories_k4_to_k8": seq[4:],
                       "on_site_residual_over_g":np.diag(h).astype(int).tolist()[4:],
                       "all_initial_j0_arrival_at_k8":read_end(h,5)}
                for (order,seq),h in zip(orders.items(),after)},
            "source_k4_moment_difference_ABBA_minus_AABB_in_g_powers":deltas,
            "final_total_kick_in_both":0,
            "midway_bank_after_two_steps_AABB_ABBA":[orders[x][6][3] for x in orders]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    testing = ap.parse_args().check
    raw = json.dumps(evaluate(),indent=2)+"\n"
    out = HERE/"independent_results.json"
    if testing:
        if out.read_text(encoding="utf8") != raw:
            raise ValueError("independent contact order result changed")
    else:
        out.write_text(raw,encoding="utf8")
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])
