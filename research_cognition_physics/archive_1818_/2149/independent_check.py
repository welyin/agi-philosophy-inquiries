"""A real occupied bond accesses one degree of freedom invisible to all parent probes."""
import argparse
import json
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def calculate():
    cfg = json.loads((HERE.parent / '2147/inputs.json').read_bytes())
    sites = cfg['periodic_cells']
    ep, ec, eb = cfg['onsite_parent_contact_and_link_pair']
    a, b = cfg['assisted_single_material_hops']
    assert sites % 2 == 0 and a == b
    shift = np.roll(np.eye(sites), 1, axis=0)
    eye = np.eye(sites)
    zero = np.zeros_like(eye)
    coupler = a*eye + b*shift
    g = cfg['onsite_birth_g']
    H = np.block([[ep*eye, g*eye, zero], [g*eye, ec*eye, coupler],
                  [zero, coupler.T, eb*eye]])
    n = len(H)
    P = np.eye(n)[:, :sites]
    loaded = np.eye(n)[:, 2*sites]
    dark = np.zeros(n)
    dark[2*sites:] = (-1.)**np.arange(sites) / np.sqrt(sites)
    assert np.allclose(H @ dark, eb*dark) and np.allclose(P.T @ dark, 0.)
    basis, _ = np.linalg.qr(dark[:, None], mode='complete')
    visible = basis[:, 1:]
    energies, V = np.linalg.eigh(H)
    reduced, W = np.linalg.eigh(visible.T @ H @ visible)
    visible_probes = visible @ W
    krylov = np.column_stack((P, H @ P, H @ H @ P))
    assert np.linalg.matrix_rank(krylov) == n-1
    assert np.linalg.matrix_rank(np.column_stack((krylov, loaded))) == n
    thermal = []
    for beta in (0., 1/192, .5, 2.):
        w, wr = np.exp(-beta*energies), np.exp(-beta*reduced)
        full_block = (P.T @ V*w) @ (P.T @ V).T
        red_block = (P.T @ visible_probes*wr) @ (P.T @ visible_probes).T
        assert np.allclose(red_block, full_block, atol=1e-12)
        assert abs(w.sum()-wr.sum()-np.exp(-beta*eb)) < 3e-12
        thermal.append(dict(beta=round(beta,10), parent_fraction_full=round(float(np.trace(full_block)/w.sum()),10),
                            parent_fraction_reduced=round(float(np.trace(red_block)/wr.sum()),10)))
    dark_weight = abs(loaded @ dark)**2
    U = (V*np.exp(-1j*.7*energies)) @ V.T
    state = loaded.astype(complex)
    Q = np.eye(n)-P @ P.T
    for _ in range(100):
        state = Q @ U @ state
    missed = np.vdot(state,state).real
    assert missed >= dark_weight-1e-12
    assert abs(abs(dark @ state)**2-dark_weight) < 1e-12
    return dict(complete_dimension=n, parent_accessible_dimension=n-1,
                accessible_with_one_original_loaded_bond=n,
                invisible_weight_from_real_bond=round(float(dark_weight),10),
                all_parent_returns_cumulative_upper_bound=round(float(1-dark_weight),10),
                missed_after_100_probes=round(float(missed),10),
                half_gap_at_beta_zero=round(float(1/(2*69)),10), thermal_batches=thermal)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    result = json.dumps(calculate(), indent=2) + '\n'
    dest = HERE / 'independent_results.json'
    if parser.parse_args().check:
        assert result == dest.read_text(encoding='utf8')
    else:
        dest.write_text(result, encoding='utf8')
    print('extra loaded-bond preparation and absolute thermal fractions verified')
