"""Independently test finite translation characters and an omitted payment on shell."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def run():
    c, beta, gap = 4., .6, 2.
    g = 1 / np.sqrt(1-beta**2)
    # Co-moving material pair, physical labels are (lab E, c px).
    cargo = g*np.array([[12., 12.*beta],[12.+gap,(12.+gap)*beta]])
    ref = g*np.array([[7.,7.*beta],[7.+gap,(7.+gap)*beta]])
    full = (cargo[:,None,:] + ref[None,:,:]).reshape(4,2)
    times = np.array([.7, -.2])  # contracted with (E,cp) in sign convention (dt,-dx/c)
    displacement = np.array([.3, .4])
    def char(a):
        return np.diag(np.exp(-1j * (full @ (a * [1,-1]))))
    assert np.allclose(char(times) @ char(displacement), char(times + displacement))
    equal_shell = np.eye(4, dtype=complex)
    equal_shell[1:3,1:3] = np.array([[1,1],[1,-1]]) / np.sqrt(2)
    assert np.linalg.norm(char(times) @ equal_shell - equal_shell @ char(times)) < 1e-12
    # The exact same apparent flip on a lone material, with the compensating partner missing.
    unpaid = np.kron(np.array([[0,1],[1,0]]), np.eye(2))
    mismatch = np.linalg.norm(char(times) @ unpaid - unpaid @ char(times),ord=2)
    assert mismatch > .1
    # Independent boost using the two null components of the phase covector and displacement.
    q = full[2]
    null_momentum = np.array([q[0] + q[1], q[0]-q[1]])
    null_event = np.array([sum(times), times[0]-times[1]])
    boost = np.array([1.4,1/1.4])
    phase = np.dot(null_momentum * boost, (null_event * boost)[::-1]) / 2
    assert abs(phase - q @ (times*[1,-1])) < 1e-12
    # Reconstruct the lapse difference from recoil without subtracting two elapsed times.
    config = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    flights = json.loads((HERE / config["previous"]).read_text(encoding="utf8"))
    logged = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    free_flight = []
    for trial, reported in zip(flights["trials"], logged["trials"]):
        energy = trial["cargo_energy_after"]
        p = trial["momentum_after"]
        static_energy = np.sqrt(energy**2 - (config["speed"] * p)**2)
        delay = flights["distance"] * p / (energy + static_energy)
        phase_difference = config["initial_relative_phase"] + config["rest_gap"] * delay / config["hbar"]
        changed = float((1 + np.cos(phase_difference)) / 2)
        accessory_energy = energy * config["accessory_one_excitation_rest_energy"] / static_energy
        assert abs(changed - reported["wrong_single_lab_clock_output"]) < 1e-9
        assert abs(accessory_energy - reported["separate_accessory_energy"]) < 1e-9
        free_flight.append(changed)
    return {"wrong_clock_probabilities": free_flight, "finite_translation_composition": True, "full_paid_contact_commutes": True,
            "unpaid_contact_commutator_norm": float(mismatch), "boosted_character_phase": float(phase)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    data=run()
    p=HERE/"independent_results.json"
    if parser.parse_args().write:
        p.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        old=json.loads(p.read_text(encoding="utf8"))
        for key in data:
            np.testing.assert_allclose(old[key],data[key],atol=1e-12)
    print("2783: translation, compensating energy sector and moving-frame phase verified")
