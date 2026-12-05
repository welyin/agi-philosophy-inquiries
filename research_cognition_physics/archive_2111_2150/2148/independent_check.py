"""Energy bill of one actual, local parent read. Energies in J0."""
import argparse
import json
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def calculate():
    cfg = json.loads((HERE.parent / '2147/inputs.json').read_bytes())
    size = cfg['periodic_cells']
    ep = cfg['onsite_parent_contact_and_link_pair'][0]
    g = cfg['onsite_birth_g']
    a, b = cfg['assisted_single_material_hops']
    H = np.diag(np.tile(cfg['onsite_parent_contact_and_link_pair'], size)).astype(float)
    for x in range(size):
        p, c, link = 3*x, 3*x+1, 3*x+2
        right = 3*((x+1) % size)+1
        for i, j, amplitude in ((p, c, g), (c, link, a), (link, right, b)):
            H[i, j] = H[j, i] = amplitude
    energy, V = np.linalg.eigh(H)
    P = np.diag([1.] + [0.]*(len(H)-1))
    Q = np.eye(len(H)) - P
    feedback = np.eye(len(H))[[0, 2, 1, *range(3, len(H))]]
    assert np.allclose(feedback @ P, P)
    groups = np.split(np.arange(len(H)), np.where(np.diff(energy) > 1e-8)[0]+1)
    rows = []
    for indices in groups:
        E = energy[indices].mean()
        vectors = V[:, indices]
        rho = vectors @ vectors.T / len(indices)
        yes, no = P @ rho @ P, Q @ rho @ Q
        p = np.trace(yes)
        expected = p*(ep-E)
        yes_gain = np.trace(H @ yes) - E*p
        no_gain = np.trace(H @ no) - E*(1-p)
        assert abs(yes_gain-expected) < 4e-14 and abs(no_gain-expected) < 4e-14
        assert abs(np.trace(P @ feedback @ no @ feedback.T)) < 1e-13
        modified = np.trace(H @ (yes + feedback @ no @ feedback.T)) - E
        rows.append((E, len(indices), p, 2*expected, modified))
    thermal = []
    for beta in (1/192, .5, 1.):
        weights = np.array([n*np.exp(-beta*e) for e, n, *_ in rows])
        weights /= weights.sum()
        p, bill, other = weights @ np.array([r[2:] for r in rows])
        assert bill > 0 and abs(other-bill) > 1e-6
        thermal.append(dict(beta=round(beta,10), probability_yes=round(p,10),
                            mean_material_gain=round(bill,10),
                            mean_gain_with_additional_conditional_swap=round(other,10)))
    return dict(energy_bins=len(rows), complete_balance_in_every_bin=True,
                minimum_energy_conditioned_change=round(min(r[3] for r in rows),10),
                maximum_energy_conditioned_change=round(max(r[3] for r in rows),10),
                thermal_batches=thermal)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    result = json.dumps(calculate(), indent=2) + '\n'
    dest = HERE / 'independent_results.json'
    if parser.parse_args().check:
        assert result == dest.read_text(encoding='utf8')
    else:
        dest.write_text(result, encoding='utf8')
    print('local parent read: full conditional energy bill verified')
