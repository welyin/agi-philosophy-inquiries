"""Exchange the actual delivered qutrits and compare their original partners."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def previous(path):
    return json.loads((HERE / path).read_bytes())


def rounded(item):
    return np.round(np.asarray(item), 9).tolist()


def gibbs(energy, beta):
    e, u = np.linalg.eigh(energy)
    weights = np.exp(-beta * (e - e.min()))
    return (u * (weights / weights.sum())) @ u.conj().T


def odd(projector, a, b):
    return float(np.trace(projector @ np.kron(a, b)).real)


def audit():
    material = previous("../2316/inputs.json")
    thermal = previous("../2317/inputs.json")
    old_edge = previous("../../archive_2001_2033/2011/results.json")["dimension_and_transport"]
    assert old_edge["active_edge_dimension"] == 9 and thermal["fixed_receiver_sum"] == 14
    assert material["daughter_stock_levels"] == [14, 10]
    beta = thermal["temperature_multiples"][0]
    direction = np.exp(1j * np.array([0., .7, -1.1])) / np.sqrt(3)
    p = np.outer(direction, direction.conj())
    b = np.diag(material["singlet_shifts"])
    g = material["rank_one_frequency_in_clock_units"]
    h = [g * p + (r - material["baseline"]) * material["count_slope_in_clock_units"] * b
         for r in material["daughter_stock_levels"]]
    a, d = (gibbs(energy, beta) for energy in h)
    swap = np.eye(9).reshape(3, 3, 3, 3).swapaxes(0, 1).reshape(9, 9)
    minus = (np.eye(9) - swap) / 2
    plus = np.eye(9) - minus
    dims = [round(np.trace(plus)), round(np.trace(minus))]
    assert dims == [6, 3]
    q_aa, q_dd, q_ad = (odd(minus, first, second) for first, second in [(a, a), (d, d), (a, d)])
    z0 = 2 + np.exp(-beta*g)
    commuting = sorted((1 - (1 + np.expm1(-beta*g)*w) / z0)/2 for w in np.linalg.eigvalsh(d))
    gap = min(abs(q_ad - v) for v in commuting)
    assert gap > .01
    phases = np.exp(2j*np.pi*np.arange(3)[:, None]*np.arange(3)/3) / np.sqrt(3)
    rotated = [phases @ rho @ phases.conj().T for rho in (a, d)]
    assert abs(odd(minus, *rotated)-q_ad) < 1e-12
    assert abs(2*q_ad-q_aa-q_dd - np.linalg.norm(a-d, "fro")**2/2) < 1e-12

    # Each outgoing material is half of an independent edge Bell pair. A measurement
    # on both dual edge ends can steer only a selected subensemble of their partners.
    high = np.array(dims)/9
    goal = np.array([1-q_dd, q_dd])
    single_pass = np.min(high/goal)
    accept = single_pass*goal/high
    effect = accept[0]*plus.T + accept[1]*minus.T
    delivered = effect.T/np.trace(effect)
    assert abs(np.trace(minus @ delivered)-q_dd) < 1e-12
    assert abs(np.trace(effect)/9-single_pass) < 1e-12
    np.testing.assert_allclose(np.trace(delivered.reshape(3,3,3,3), axis1=1, axis2=3), np.eye(3)/3)
    # Trusted purification and independent arrivals. Entries are low/high raw swap signs.
    eig, u = np.linalg.eigh(d)
    sqrt_rho = (u*np.sqrt(eig)) @ u.conj().T
    paired = np.einsum("il,jk->ijlk", sqrt_rho, sqrt_rho).reshape(9,9)
    parity = [plus, minus]
    before = np.array([[np.linalg.norm(l @ paired @ r.T, "fro")**2 for r in parity] for l in parity])
    np.testing.assert_allclose(before, np.diag(goal), atol=1e-12)
    rival = np.outer(goal, high)
    high_filtered = np.outer(goal, goal)
    joint_pass = np.min(np.diag(rival)/goal)
    joint_accept = np.diag(joint_pass*goal/np.diag(rival))
    np.testing.assert_allclose(rival*joint_accept, joint_pass*before, atol=1e-12)
    assert abs(joint_pass-1/3) < 1e-12
    return {
        "round": 2318, "beta": beta, "fixed_r_plus_h": 14, "daughter_preparation_r": [14,10],
        "material_minor_eigenvalues_at_10": rounded(np.linalg.eigvalsh(d)),
        "odd_probability_14_14__10_10__14_10": rounded([q_aa, q_dd, q_ad]),
        "all_commuting_cross_odd_at_fixed_spectra": rounded(commuting),
        "separation_from_commuting": rounded(gap),
        "half_hilbert_schmidt_distance_squared": rounded(2*q_ad-q_aa-q_dd),
        "fresh_edge_all_odd": rounded(high[1]),
        "only_high_sign_selection_for_10_10": {
            "maximum_acceptance": rounded(single_pass),
            "accept_given_even_odd": rounded(accept),
            "independent_low_high_mismatch_after": rounded(high_filtered[0,1]+high_filtered[1,0]),
        },
        "original_partner_matter_sign_table_for_10_10": rounded(before),
        "fresh_raw_sign_table": rounded(rival),
        "joint_filter_perfect_sign_table_with_original_marginals": {
            "maximum_acceptance": rounded(joint_pass), "accept_given_even_odd_pairs": rounded(joint_accept),
            "unconditional_matching_table_at_maximum": rounded(rival*joint_accept),
        },
        "all_denominators": "Per two ready thermal materials and two eligible arrivals, before any parity selection.",
        "experimental": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    raw = (json.dumps(audit(), indent=2, allow_nan=False) + "\n").encode()
    target = HERE / "independent_results.json"
    if args.check:
        if target.read_bytes() != raw:
            raise SystemExit("2318 independent result mismatch")
    else:
        with target.open("xb") as fp:
            fp.write(raw)
    print("2318 independent", hashlib.sha256(raw).hexdigest()[:12])
