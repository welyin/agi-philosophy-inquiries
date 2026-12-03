"""Finite-window error of spectator compression, with physical in-pair symmetry flags."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def objects():
    # Six weak spins and a two-spin mediator; the heat pair X is resolved
    # by its two eigenvectors, and recombined into the measured jump amplitude.
    trio = []
    for k in range(4):
        v = np.array([sum(w) == k for w in itertools.product(range(2), repeat=3)], float)
        trio.append(v / np.linalg.norm(v))
    d = sum((-1)**j * np.kron(trio[j], trio[3-j]) for j in range(4)) / 2
    weak_double = np.eye(8) - sum(np.outer(v, v) for v in trio)
    local = np.kron(weak_double, weak_double)
    eye6 = np.eye(64)
    # J^2 = sum_{i<j}P_ij - 3 I for six spin halves.
    swaps6 = [eye6.reshape((2,)*6+(64,)).swapaxes(i,j).reshape(64,64)
              for i in range(6) for j in range(i+1,6)]
    j2 = sum(swaps6) - 3 * eye6
    vals, vecs = np.linalg.eigh(j2)
    singlets = vecs[:, np.abs(vals) < 1e-7]
    target = local @ (singlets @ singlets.T)
    even = eye6
    for i, j in ((1,2),(4,5)):
        parity = eye6.reshape((2,)*6+(64,)).swapaxes(i,j).reshape(64,64)
        even = even @ ((eye6+parity)/2)
    s = np.array([0.,1.,-1.,0.])/np.sqrt(2)
    triplets = [np.array([1.,0.,0.,0.]), np.array([0.,1.,1.,0.])/np.sqrt(2),
                np.array([0.,0.,0.,1.])]
    initial = np.column_stack([np.kron(d,s)/np.sqrt(2)]
                              + [np.kron(d,v)/np.sqrt(6) for v in triplets])
    eye = np.eye(256)
    spin_contacts = []
    for i in range(6):
        swap = eye.reshape((2,)*8+(256,)).swapaxes(i,6).reshape(256,256)
        spin_contacts.append(swap/2-eye/4)
    return (initial, np.kron(target,np.eye(4)), np.kron(even,np.eye(4)),
            np.kron(eye6,np.eye(4)-np.outer(s,s)), spin_contacts)


def evaluate(delta_a, delta_b, time, setup):
    initial, target, even, bus1, bonds = setup
    lam = [1,2+delta_a,2-delta_a,4,2+delta_b,2-delta_b]
    interaction = sum(x*h for x,h in zip(lam,bonds))
    blocks = []
    # The energy shell is fixed by the total number of up spins.
    for g in (1.2,-1.2):
        h = (3+g)*bus1 + interaction
        out = np.zeros_like(initial, dtype=complex)
        for pop in (3,4,5):
            idx = [i for i in range(256) if i.bit_count()==pop]
            vals, vecs = np.linalg.eigh(h[np.ix_(idx,idx)])
            out[idx] = vecs @ (np.exp(-1j*time*vals)[:,None] * (vecs.T@initial[idx]))
        blocks.append(out)
    accepted = target @ ((blocks[0]-blocks[1])/2)
    sym = even @ accepted
    prob = np.linalg.norm(accepted)**2
    return prob, np.linalg.norm(accepted-sym)**2


def report():
    setup = objects()
    time = 0.75
    ideal, no_flag = evaluate(0,0,time,setup)
    assert no_flag < 1e-20
    rows = []
    for a,b in ((0.01,0.02),(0.1,0.2),(0.3,0.05)):
        p, odd = evaluate(a,b,time,setup)
        reflected, other_odd = evaluate(-a,b,time,setup)
        assert abs(p-reflected)+abs(odd-other_odd) < 1e-12
        eps = time*(abs(a)+abs(b))
        even_low = max(0.,np.sqrt(ideal)-eps**2/2)**2
        even_high = (np.sqrt(ideal)+eps**2/2)**2
        assert even_low <= p-odd+1e-14 <= even_high+2e-14 and odd<=eps**2
        rows.append({"contact_errors":[a,b],"conditional_jump_and_collect":float(f"{p:.9g}"),
                     "also_odd_in_spectator_pair":float(f"{odd:.9g}"),
                     "conditional_even_bounds":[float(f"{even_low:.9g}"),float(f"{even_high:.9g}")]})
    return {"ideal_conditional_jump_and_collect":float(f"{ideal:.9g}"),"rows":rows,
            "per_loaded_six_batch_multiplier":"(4096/54745201)/5"}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(report(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert path.read_bytes()==data
        print("2539 independent",hashlib.sha256(data).hexdigest()[:12])
    else:
        path.write_bytes(data)
