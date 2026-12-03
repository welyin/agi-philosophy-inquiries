"""Check the legacy colour vertex, both material transfers, and remote records."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=CFG["numerical_tolerance"], rtol=0)


def rounded(number):
    return round(float(np.real(number)), 12)


def calculate():
    original = runpy.run_path(str(HERE / CFG["original_loader"]))
    birth, vertex, _, _ = original["original_objects"]()
    contract = json.loads((HERE / CFG["original_contract"]).read_bytes())
    d = CFG["dimension"]
    identity = np.eye(d)
    n_pair = d*d
    swap = np.eye(n_pair).reshape(d, d, n_pair).swapaxes(0, 1).reshape(n_pair, n_pair)
    antisymmetric = (np.eye(n_pair)-swap)/2
    singlet = birth @ [0., 1.]
    spin_projector = np.outer(singlet, singlet.conj())
    expected = np.einsum("ijkl,abcd->iajbkcld", antisymmetric.reshape(d,d,d,d),
                         spin_projector.reshape(2,2,2,2)).reshape(36, 36)
    close(vertex.conj().T @ vertex, expected)
    close(vertex @ vertex.conj().T, identity)
    load_spin = np.einsum("ijxy,ab->iajbxy", np.eye(n_pair).reshape(d,d,d,d),
                          singlet.reshape(2,2)).reshape(36, n_pair)
    site_map = swap @ load_spin.conj().T @ vertex.conj().T @ vertex @ load_spin
    close(site_map, -antisymmetric)
    # Ignore only the common sign due to site ordering, never a relative route.
    site_map = -site_map
    pair = (identity / np.sqrt(d)).ravel()
    route = np.kron(site_map, identity) @ np.kron(identity, pair[:,None])
    close(route.conj().T @ route, identity/3)
    clock = np.diag(np.exp(2j*np.pi*np.arange(d)/d))
    shift = np.roll(identity, 1, axis=0)
    errors, probabilities, corrected = [], [], []
    for step in range(d):
        for tick in range(d):
            unitary = np.linalg.matrix_power(shift,step) @ np.linalg.matrix_power(clock,tick)
            bell = (unitary/np.sqrt(d)).ravel()
            kraus = np.einsum("jk,ijkr->ir",bell.conj().reshape(d,d),route.reshape(d,d,d,d))
            adj = unitary.conj().T
            close(kraus,(np.trace(adj)*identity-adj)/(2*d))
            prob = rounded(np.trace(kraus.conj().T @ kraus)/d)
            errors.append(kraus)
            probabilities.append(prob)
            corrected.append(unitary @ kraus)
    close(np.sum(probabilities),1/3)
    # Test a linear basis of all complex matrix units, including unknown coherences.
    for left in range(d):
        for right in range(d):
            rho = np.outer(identity[:,left], identity[:,right])
            channel = sum(k @ rho @ k.conj().T for k in errors)
            close(3*channel, (rho+np.trace(rho)*identity)/4)
            close(3*sum(k @ rho @ k.conj().T for k in corrected),rho)
    choi = sum(np.outer(k.ravel(), k.ravel().conj()) for k in errors)
    close(np.trace(choi),1)
    close(pair @ choi @ pair,1/3)
    close(np.linalg.eigvalsh(choi),[1/12]*8+[1/3])
    interval = CFG["holdout_time_g_over_hbar"]
    delta = CFG["holdout_detuning_over_g"]
    s = np.sin(interval*np.sqrt(1+delta**2/4))**2/(1+delta**2/4)
    close(s, 0.5)
    spins = np.eye(4)
    spin_rates = np.abs(spins @ singlet)**2/3
    close(spin_rates,[0,1/6,1/6,0])
    charges = contract["charges_in_thirds"]
    energies = contract["resonance_energy_units"]
    assert charges["a"]+charges["b"]==charges["c"]
    assert energies["a"]+energies["b"]==energies["c"]
    assert charges["a"]-charges["b"]==3
    return {
        "bright_rank_in_36_inputs":int(np.linalg.matrix_rank(expected)),
        "two_occupancy_flags_for_arbitrary_unknown_colour":rounded(1/3),
        "rightward_charge_in_thirds_b_then_a":[-charges["b"],charges["a"]],
        "conditional_known_pure_colour_return":0.5,
        "conditional_unassisted_partner_bell_return":rounded(1/3),
        "conditional_unassisted_half_diamond_to_ideal":rounded(2/3),
        "joint_raw_nine_remote_bell_outcomes":probabilities,
        "conditional_optimal_partner_fidelity_per_count_of_coarse_messages":
            [rounded(1/3+(m-1)/12) for m in range(1,10)],
        "conditional_exact_recovery_with_full_message":1,
        "detuned_two_step_raw_flags":rounded(s*s/3),
        "raw_flags_for_product_spins_00_01_10_11":[rounded(p) for p in spin_rates],
        "maximally_mixed_two_spins_raw_flags":rounded(np.mean(spin_rates))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    wire = json.dumps(result,indent=2)+"\n"
    path = HERE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8"))==result
    else:
        path.write_text(wire,encoding="utf8")
    print("1927 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
