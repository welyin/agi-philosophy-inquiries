"""Causal implementation of the shared cost on the full 4 x 4 count space."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np


HERE = Path(__file__).resolve().parent
COUNT = 4


def propagator(h, duration):
    values, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j * duration * values)) @ vectors.conj().T


def carried_phase(phi):
    # Columns cover the entire input, including any coherences with an old partner.
    initial = np.zeros((COUNT, COUNT, COUNT, COUNT**2), complex)
    for left in range(COUNT):
        for right in range(COUNT):
            initial[left, right, 0, COUNT * left + right] = 1
    outgoing = initial.copy()
    returned = initial.copy()
    for left in range(COUNT):
        outgoing[left] = np.roll(initial[left], left, axis=1)
    # The carrier is at R. The L operator is untouched during this step.
    for right in range(COUNT):
        for mark in range(COUNT):
            outgoing[:, right, mark, :] *= np.exp(-1j * phi * (mark - right)**2)
    for left in range(COUNT):
        returned[left] = np.roll(outgoing[left], -left, axis=1)
    return returned.reshape(COUNT**2, COUNT, COUNT**2)


def fft_free_probability(phi, right):
    left_pair = np.exp(-1j * phi * (np.array([0, 1]) - right)**2)
    return abs(left_pair.sum()/2)**2


def calculate():
    levels = np.arange(COUNT)
    cost = np.diag((levels[:, None] - levels[None, :]).ravel()**2)
    for phi in (0.143, np.pi/4, np.pi/2):
        physical = carried_phase(phi)
        assert np.max(abs(physical[:, 1:, :])) < 1e-13
        assert np.max(abs(physical[:, 0, :] - propagator(cost, phi))) < 1e-13
    # Choose remote counts 0,2. At phi=pi/4 the local Ramsey outputs differ.
    ramsey = [fft_free_probability(np.pi/4, r) for r in (0, 2)]
    assert np.allclose(ramsey, [(2+np.sqrt(2))/4, (2-np.sqrt(2))/4])
    raise_local = np.diag(np.sqrt((3-levels[:-1])*(levels[:-1]+1)), 1)
    contact = raise_local + raise_local.T
    potential = 0.16 * (np.kron(contact, np.eye(4)) + np.kron(np.eye(4), contact))
    comm_norm = np.linalg.norm(cost@potential - potential@cost, 2)
    duration = 8
    exact = propagator(cost+potential, duration)
    simulation = []
    for slots in (16, 64, 256):
        dt = duration/slots
        charged = carried_phase(dt)[:, 0, :]
        step = charged @ propagator(potential, dt)
        actual = np.linalg.matrix_power(step, slots)
        err = np.linalg.norm(actual-exact, 2)
        upper = comm_norm * duration**2/(2*slots)
        assert err < upper
        simulation.append({"round_trips": slots, "operator_error": round(float(err), 8),
                           "commutator_bound": round(float(upper), 8),
                           "unfiltered_joint_k1": round(float(abs(actual[5, 0])**2), 8)})
    return {"meter_levels": COUNT, "input_columns": COUNT**2,
            "ramsey_left_plus_for_remote_zero_two": np.round(ramsey, 9).tolist(),
            "ideal_return_of_left_count_bell_pair_after_unphase": 1,
            "same_return_if_carrier_count_copied_to_permanent_page": 0.5,
            "delta_in_energy_units": 1, "local_contact_in_energy_units": 0.16,
            "simulated_time_in_inverse_energy": duration,
            "exact_unfiltered_joint_k1":round(float(abs(exact[5, 0])**2), 8),
            "finite_simulation": simulation}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outcome = calculate()
    if args.check:
        assert outcome == json.loads((HERE / "independent_results.json").read_bytes())
        print("2191 verified coherent carrier, remote Ramsey and finite split evolution")
    else:
        print(json.dumps(outcome, indent=2))
