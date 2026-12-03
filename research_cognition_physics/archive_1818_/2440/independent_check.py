"""Check consecutive equilibrium probes and the retained mechanical signal on one source."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


identity = np.eye(2)
p_bond = np.diag([1., -1.])
r_bond = (np.array([[0., 3.**.5], [3.**.5, 0.]]) - p_bond) / 2
history = 1j * (p_bond @ r_bond - r_bond @ p_bond) / 3.**.5
counts = np.array([[(word >> i) & 1 for i in range(3)] for word in range(8)])


def thermodynamic_contact(duration):
    hamiltonian = np.zeros((16, 16))
    for word, bits in enumerate(counts):
        for i, j, bond in [(0, 1, identity), (1, 2, r_bond), (2, 0, p_bond)]:
            if bits[i] != bits[j]:
                target = word ^ (1 << i) ^ (1 << j)
                hamiltonian[2*target:2*target+2, 2*word:2*word+2] = bond
    conserved = np.kron(np.diag(1-2*counts[:, 2]), history)
    assert np.allclose(hamiltonian @ conserved, conserved @ hamiltonian)
    energies, states = np.linalg.eigh(hamiltonian)
    return (states * np.exp(-1j * duration * energies)) @ states.conj().T


def entropy(density):
    values = np.linalg.eigvalsh(density)
    positive = values[values > 1.e-14]
    return -np.dot(positive, np.log(positive))


def clean(x):
    return round(float(np.real(x)), 10) + 0.


def run(duration, occupation, label, batches=6):
    propagator = thermodynamic_contact(duration)
    weights = np.prod(np.where(counts, occupation, 1-occupation), axis=1)
    thermal = np.diag(weights)
    energy = (counts * weights[:, None]).sum(axis=0)
    assert np.allclose(energy, occupation)
    def evolve(source):
        joint = propagator @ np.kron(thermal, source) @ propagator.conj().T
        tensor = joint.reshape(8, 2, 8, 2)
        return joint, np.trace(tensor, axis1=0, axis2=2), np.trace(tensor, axis1=1, axis2=3)
    _, unital, _ = evolve(identity)
    _, response, heat_operator = evolve(history)
    assert np.allclose(unital, identity)
    decay = np.trace(history @ response).real/2
    assert np.allclose(response, decay * history)
    flip_weight = 0.
    for out in range(8):
        for start in range(8):
            if counts[out, 2] != counts[start, 2]:
                amplitude = propagator[2*out:2*out+2, 2*start:2*start+2]
                flip_weight += weights[start] * np.linalg.norm(amplitude)**2/2
    assert np.isclose(decay, 1-2*flip_weight)
    heat = np.diag(heat_operator).real @ counts / 2
    assert np.isclose(heat[2], 0) and np.isclose(heat[0]+heat[1], 0)
    def ruler(source):
        challenge = (identity - 1j*p_bond) / np.sqrt(2)
        # One excitation in two relative modes gives 4 - 2 <R_after>.
        return 4 - 2*np.trace(r_bond @ challenge @ source @ challenge.conj().T).real
    source = (identity + label * history) / 2
    before = entropy(source)
    increments = []
    readings = [clean(ruler(source))]
    entropy_terms = []
    for index in range(batches):
        joint, after, ports = evolve(source)
        gains = np.diag(ports).real @ counts - energy
        assert np.allclose(gains, label * decay**index * heat)
        assert np.allclose(ruler(after), 4 - np.sqrt(3)*label*decay**(index+1))
        correlations = entropy(after)+entropy(ports)-entropy(joint)
        relative_entropy = -entropy(ports)-np.dot(np.diag(ports).real, np.log(weights))
        assert min(correlations, relative_entropy)>-1.e-10
        assert np.isclose(correlations+relative_entropy, entropy(after)-entropy(source))
        increments.append(clean(gains[1]))
        readings.append(clean(ruler(after)))
        entropy_terms.append(clean(correlations + relative_entropy))
        source = after
    total = np.sum(increments)
    series = sum(decay**index for index in range(batches))
    assert np.isclose(total, label*heat[1]*series)
    assert np.isclose(sum(entropy_terms), entropy(source)-before)
    limit = None if np.isclose(decay, 1) else clean(label*heat[1]/(1-decay))
    return dict(duration=duration, excitation_probability=occupation, history_eigenvalue=label,
                chirality_retention=clean(decay), signed_port1_each=increments,
                port1_sum=clean(total), infinite_sequence_expected_port1_sum=limit,
                final_ruler_for_each_stopping_time=readings, source_entropy_gain_nats=entropy_terms)


def compute():
    rows = [run(duration, occupation, label)
            for duration, occupation in [(.5, 1/3), (1., 1/3), (.5, .5)]
            for label in (1, -1)]
    assert rows[0]["chirality_retention"] < 1
    assert rows[0]["signed_port1_each"][0] != 0
    assert rows[4]["signed_port1_each"] == [0.]*6
    return dict(round=2440, check="fresh independent equal-temperature addresses for each encounter",
                rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(compute(), indent=2, ensure_ascii=False) + "\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if args.check or target.exists():
        assert target.read_bytes() == raw
    else:
        target.write_bytes(raw)
    print("2440 independent", hashlib.sha256(raw).hexdigest()[:12])

