"""Finite-source recoil from accessible interference and exact energy bookkeeping."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def spectral_root(state):
    values, vectors = np.linalg.eigh(state)
    return (vectors*np.sqrt(np.maximum(values, 0)))@vectors.conj().T


def fidelity_root(state, other):
    return float(np.linalg.svd(spectral_root(state)@spectral_root(other), compute_uv=False).sum())


def fringe_state(value):
    return np.array([[1, np.conj(value)], [value, 1]], dtype=complex)/2


def close_on_tree(states, probabilities, hoppings):
    amplitudes = [spectral_root(states[0])]
    for state in states[1:]:
        root = spectral_root(state)
        left, _, right = np.linalg.svd(amplitudes[-1].conj().T@root)
        amplitudes.append(root@right.conj().T@left.conj().T)
    kinetic = np.zeros((len(states), len(states)))
    lower_bound = 0.
    for x, energy in enumerate(hoppings):
        y = x+1
        kinetic[x,x] += energy
        kinetic[y,y] += energy
        kinetic[x,y] = kinetic[y,x] = -energy
        f = fidelity_root(states[x], states[y])
        assert np.allclose(np.vdot(amplitudes[x], amplitudes[y]), f)
        lower_bound += 2*energy*np.sqrt(probabilities[x]*probabilities[y])*(1-f)
    for amplitude, state in zip(amplitudes, states):
        assert np.allclose(amplitude@amplitude.conj().T, state)
    source = np.sqrt(probabilities)
    output = np.stack([psi*amp.flatten() for psi, amp in zip(source, amplitudes)])
    gain = (np.trace(kinetic@output@output.conj().T) - np.vdot(source, kinetic@source)).real
    assert np.isclose(gain, lower_bound)
    return float(gain)


def spin_source():
    source_input = json.loads((HERE.parent / "2479/inputs.json").read_bytes())
    x = np.array([[0., 1.], [1., 0.]])
    left = np.diag([1.,0.])
    half_window = np.pi*source_input["source_on_clock_gT_over_pi"][0]
    detuning = np.sqrt(source_input["d_over_g_squared"])
    def evolve(h):
        values, basis = np.linalg.eigh(h)
        return (basis*np.exp(-1j*half_window*values))@basis.T
    dark, bright = evolve(x), evolve(x+detuning*left)
    outputs = []
    moved = []
    for position in range(2):
        # Columns are bright and dark paths of the original balanced source tag.
        pair = np.column_stack((bright[:,position], dark[:,position]))/np.sqrt(2)
        outputs.append(pair.T@pair.conj())
        moved.append(float(np.sum(abs(pair[1-position])**2)))
    f = fidelity_root(*outputs)
    ground = np.array([1.,-1.])/np.sqrt(2)
    gain = sum(np.vdot(u@ground, (x+np.eye(2))@u@ground).real for u in (dark,bright))/2
    assert np.allclose(moved, [2/9,2/9])
    assert np.isclose(gain, 5/9) and np.isclose(f, 2/3)
    return outputs, f, gain


def finite_closed_checks():
    # K=I-X on a single source edge. Battery gaps are 2; the read qubit is degenerate.
    energy_basis = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    n_battery = 4
    frame = np.kron(energy_basis, np.eye(n_battery*2))
    levels = np.array([2*(s+b) for s,b,q in np.ndindex(2,n_battery,2)])
    h = (frame*levels)@frame.T
    bandwidth = np.ptp(levels)
    rng = np.random.default_rng(CFG["random_seed"])
    largest_distinguishability = 0.
    tightest_slack = float("inf")
    for _ in range(CFG["number_closed_finite_models"]):
        in_energy_basis = np.zeros((len(levels),len(levels)), dtype=complex)
        for e in np.unique(levels):
            i = np.flatnonzero(levels==e)
            raw = rng.normal(size=(len(i),len(i)))+1j*rng.normal(size=(len(i),len(i)))
            block, _ = np.linalg.qr(raw)
            in_energy_basis[np.ix_(i,i)] = block
        unitary = frame@in_energy_basis@frame.T
        assert np.allclose(h@unitary, unitary@h)
        material = rng.normal(size=n_battery)+1j*rng.normal(size=n_battery)
        material /= np.linalg.norm(material)
        rest = np.kron(material, [1.,0.])
        states, losses = [], []
        for x in range(2):
            out = (unitary@np.kron(np.eye(2)[x], rest)).reshape(2,n_battery,2)
            amplitudes = out.reshape(-1,2)
            states.append(amplitudes.T@amplitudes.conj())
            losses.append(float(np.sum(abs(out[1-x])**2)))
        deficit = 1 - fidelity_root(*states)
        slack = bandwidth*np.mean(np.sqrt(losses))-deficit
        assert slack >= -1e-11
        largest_distinguishability = max(largest_distinguishability,deficit)
        tightest_slack = min(tightest_slack, slack)
    assert largest_distinguishability > 0.02
    return largest_distinguishability, tightest_slack


def material_hopping_counterexample():
    flip = np.array([[0., 1.], [1., 0.]])
    sign = np.diag([1., -1.])
    read = np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
    h = -np.kron(flip, sign)
    unitary = np.kron(np.diag([1,0]), read)+np.kron(np.diag([0,1]), sign@read@sign)
    assert np.allclose(unitary@h, h@unitary)
    records = []
    for x in (0,1):
        out = (unitary@np.kron(np.eye(2)[x],[1.,0.])).reshape(2,2)
        assert np.linalg.norm(out[1-x])==0.
        records.append(out[x])
    assert abs(np.vdot(*records))<1e-12
    return {"same_endpoint_energy_conserved": True, "source_position_error": 0, "readout_fidelity": 0}


def main():
    choices, f, actual = spin_source()
    source_deficit = 1-f
    tree_gain = close_on_tree([*choices, fringe_state(
        CFG["third_position_synthetic_fringe_modulus"]*np.exp(1j*CFG["third_position_synthetic_fringe_argument"]))],
        np.array(CFG["tree_test_position_probabilities"]), CFG["tree_test_edge_hoppings"])
    max_deficit, min_slack = finite_closed_checks()
    values = {
        "two_returned_readouts_root_fidelity_unconditioned": round(f, 10),
        "two_site_ideal_position_preserving_ground_kinetic_gain_lower_bound_in_J": round(source_deficit, 10),
        "closed_device_min_larger_end_position_error_if_total_bandwidth_8J": round((source_deficit/8)**2, 10),
        "2479_dynamic_contact_half_window_motion_for_each_initial_position": round(2/9, 10),
        "2479_dynamic_contact_ground_kinetic_gain_in_J": round(float(actual),10),
        "three_site_synthetic_tree_achieved_minimum_gain": round(tree_gain, 9),
        "independent_closed_energy_sector_unitaries": CFG["number_closed_finite_models"],
        "largest_observed_one_minus_fidelity_root": round(max_deficit, 8),
        "smallest_nonnegative_margin_in_random_check": round(min_slack, 8),
        "operator_valued_hopping_counterexample": material_hopping_counterexample()
    }
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    payload = (json.dumps(values, indent=2)+"\n").encode("utf8")
    target = HERE/"results.json"
    if args.check:
        if target.read_bytes() != payload:
            raise ValueError("Saved source-motion bounds differ")
    else:
        target.write_bytes(payload)
    print("2481", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
