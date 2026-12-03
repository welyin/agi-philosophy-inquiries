"""Exchange two images of the actual three-source converter, then split and weigh."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def close(x, y):
    np.testing.assert_allclose(x, y, atol=6e-12, rtol=0)


def number_gate(count, angle):
    hop = np.zeros((count+1, count+1))
    for k in range(count):
        hop[k+1, k] = math.sqrt((count-k)*(k+1))
    values, vectors = np.linalg.eigh(hop+hop.T)
    return (vectors*np.exp(-1j*angle*values)) @ vectors.T


def tensor(energy, momentum):
    four = np.r_[energy, momentum]
    return np.outer(four, four)/energy


def check_capture(mass, omega):
    # Vacuum/ready is stationary. k=3 has both an even scalar lump and an odd Dirac lump.
    packet_units = np.array([1, 2, 3, 3])
    fermion_parity = np.array([0, 0, 0, 1])
    gate = np.eye(9, dtype=complex)
    gate[1:, 1:] = -1j*np.block([[np.zeros((4,4)),np.eye(4)], [np.eye(4),np.zeros((4,4))]])
    close(gate.conj().T @ gate, np.eye(9))
    for sign in (-1,1):
        for ready, labels in [(mass, mass+packet_units*omega), (0,sign*packet_units),
                              (0,fermion_parity), (0,sign*fermion_parity)]:
            observable = np.r_[ready, labels, labels]
            close(observable[:,None]*gate, gate*observable[None,:])
        source = np.eye(9)[:, 1:5]
        close((gate@source).conj().T@(gate@source), np.eye(4))


def run():
    legacy = runpy.run_path(str(HERE / CFG["legacy_converter"]))
    source = legacy["physical_inputs"]()
    old = legacy["catalogue"]()
    kind, momenta, flag = CFG["second_image"]
    other_image = (kind, tuple(momenta), flag)
    first = tuple(CFG["incoming_word_exchanged"])
    second = next(word for word in old if old[word] == other_image)
    assert old[first] == ("Dirac", (3, 0, 0), 0) and second == (1, 1, 2)
    alternative = old.copy()
    alternative[first], alternative[second] = old[second], old[first]
    assert set(alternative.values()) == set(old.values()) and len(set(old.values())) == 27
    assert legacy["count"](first) == legacy["count"](second) == 3
    for database in (old, alternative):
        selected = [word for word,(species,labels,receipt) in database.items()
                    if receipt==0 and species in ("KG","Dirac") and labels==(3,0,0)]
        assert set(selected) == {first,second}
    incoming = np.array([1., 0., 0.])
    omega = math.sqrt(2.)
    for sign in (-1, 1):
        close(tensor(3*omega, 3*sign*incoming), 3*tensor(omega, sign*incoming))
    mass = json.loads((HERE / CFG["legacy_capture"]).read_bytes())["receiver_rest_mass"]
    check_capture(mass, omega)
    deposit = np.arange(4)*omega
    receiver_energies = mass + deposit
    receiver_masses = np.sqrt(receiver_energies**2 - np.arange(4)**2)
    assert np.diff(deposit).min() > 2*CFG["lab_energy_error_per_catcher"]
    f = np.arange(4)**2/receiver_energies
    pressure = f+f[::-1]
    assert pressure[0] > pressure[1]
    def strained_pair_energies(strain):
        one = np.sqrt(receiver_masses**2 + np.arange(4)**2/(1+2*strain))
        return one + one[::-1]
    step = 1e-5
    derivative = (strained_pair_energies(-step)-strained_pair_energies(step))/(2*step)
    np.testing.assert_allclose(derivative, pressure, rtol=0, atol=1.5e-9)
    by_source = {}
    for name, preparations in {"shared": [(r,.5) for r in source],
                               "independent": [(source.mean(axis=0),1.)]}.items():
        rates = []
        for word in (first, second):
            rate = sum(weight*math.prod(r[1, digit, digit].real for digit in word) for r,weight in preparations)
            rates.append(rate)
        close(rates, np.array([4,0] if name=="shared" else [1,1])/729)
        for r, _ in preparations:
            close(r[1], np.diag(r[1].diagonal()))
        by_source[name] = rates
    rows = {}
    for t in CFG["transmissions"]:
        angle = math.asin(math.sqrt(t))
        one, three = [np.abs(number_gate(n, angle)[:, 0])**2 for n in (1, 3)]
        d = np.array([one[0], 0., 0., one[1]])
        close(three, [math.comb(3,k)*t**k*(1-t)**(3-k) for k in range(4)])
        close(d @ deposit, three @ deposit)
        split = three[1:3].sum()
        close(split,3*t*(1-t))
        close(d@pressure-three@pressure, split*(pressure[0]-pressure[1]))
        # A different, charge- and energy-conserving three-quantum contact,
        # identical in the one-quantum sector, transports entire triples.
        endpoint_rotation = np.eye(4,dtype=complex)
        endpoint_rotation[np.ix_([0,3],[0,3])] = number_gate(1, angle)
        close(endpoint_rotation.conj().T@endpoint_rotation, np.eye(4))
        close(abs(endpoint_rotation[:,0])**2,d)
        result = {"conditional_three_split": round(float(split),10),
                  "conditional_total_positive_arm_pressure": np.round([d@pressure,three@pressure],10).tolist()}
        for name, rates in by_source.items():
            heavy_old, triple_old = rates
            p_old, p_new = triple_old*split, heavy_old*split
            result[name] = {"selected_per_trial": round(sum(rates),12),
                            "intermediate_per_trial_old_alternative": np.round([p_old,p_new],12).tolist()}
        rows[str(t)] = result
    balanced = rows["0.5"]
    assert np.ptp(balanced["conditional_total_positive_arm_pressure"]) > 2*CFG["postcapture_stress_error_per_candidate_conditional"]
    assert np.ptp(balanced["shared"]["intermediate_per_trial_old_alternative"]) > 2*CFG["rate_error_per_candidate_per_original_trial"]
    return {"other_word": list(second), "receiver_mass_spectrum": np.round(receiver_masses,10).tolist(),
            "input_same_opposite_momenta": [3, -3], "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    path = HERE / "results.json"
    output = run()
    if parser.parse_args().check:
        assert output == json.loads(path.read_bytes())
        print("1848 PASS", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
