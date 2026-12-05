"""Run the original three birth maps, pay their energy, and test an invariant two-pair receiver."""
import argparse
import hashlib
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SEED_DIR = HERE.parents[2] / "猜想" / "知行闭环的分化与物质生成猜想" / "闭环分化验证"
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=2e-13, rtol=0)


def birth_in_sign_basis(seed):
    sys.path.insert(0, str(SEED_DIR))
    try:
        encoder = importlib.import_module(seed).ENCODE
    finally:
        sys.path.pop(0)
    basis = np.array([[1, 1], [1j, -1j]]) / math.sqrt(2)
    return np.kron(basis, basis).conj().T @ encoder @ basis


def actual_carriers(gate):
    # After splitting the left leg and then its neutral child: C, C, C, untouched C.
    legs = np.kron(gate, I) @ gate
    legs = np.kron(np.kron(I, gate), I) @ legs
    return legs.reshape(2, 2, 2, 2, 2).transpose(0, 3, 1, 2, 4).reshape(16, 2)


def sector(eta):
    basis = np.eye(4)
    return np.column_stack([(basis[:, 0] + eta*basis[:, 3]) / math.sqrt(2),
                            (basis[:, 1] + eta*basis[:, 2]) / math.sqrt(2)])


def main(config):
    gate = birth_in_sign_basis(config["seed"])
    physical = actual_carriers(gate)
    orientation = np.kron(gate, gate)
    word = orientation.conj().T @ physical
    basis = np.eye(4)
    equal(word, basis[:, [1, 2]])
    equal(orientation @ word, physical)
    equal(np.kron(X, X) @ word, word @ X)
    # The first orientation is the ancestor; the relative orientation is always one.
    from_relative = basis[:, [0, 1, 3, 2]]
    equal(from_relative.T @ word, np.kron(I, I[:, [1]]))
    logical_x, logical_z = np.kron(I, X), np.kron(Z, Z)
    conjugate = np.kron(X, X)
    swap = np.eye(4)[[0, 2, 1, 3]]
    for eta in (-1, 1):
        code = sector(eta)
        equal(code.conj().T @ code, I)
        equal(conjugate @ code, eta*code)
        equal(word @ (np.array([1, eta])/math.sqrt(2)), code[:, 1])
        equal(logical_x @ code, code @ X)
        equal(logical_z @ code, code @ Z)
        embed = np.kron(I, code)
        receiver = embed @ swap @ embed.conj().T + np.eye(8) - embed @ embed.conj().T
        total_c = np.kron(I, conjugate)
        equal(receiver.conj().T @ receiver, np.eye(8))
        equal(receiver @ total_c, total_c @ receiver)
        ready = logical_x @ code[:, 1]
        # Equality on both input columns proves transmission with an arbitrary partner.
        incoming = np.kron(I, ready[:, None])
        outgoing = np.kron(I[:, [0]], code)
        equal(receiver @ incoming, outgoing)
        # Discarding the pair reference eliminates one entire input quadrature.
        y = np.array([[0, -1j], [1j, 0]])
        equal(np.trace((code @ y @ code.conj().T).reshape(2,2,2,2), axis1=1, axis2=3), np.zeros((2,2)))
    # A single receiver works for both characters and their coherences. Axes: S, g, l.
    transform = np.kron(I, from_relative)
    swap_data_relative = np.eye(8).reshape(2,2,2,8).swapaxes(0,2).reshape(8,8)
    universal_receiver = transform @ swap_data_relative @ transform.T
    symmetry = np.kron(I, conjugate)
    equal(universal_receiver @ symmetry, symmetry @ universal_receiver)
    equal(universal_receiver.conj().T @ universal_receiver, np.eye(8))
    # All four input columns may have a common external partner.
    actual_output = universal_receiver @ np.kron(I, word)
    for data in range(2):
        for ancestor in range(2):
            output = np.kron(I[:,1], from_relative[:,2*ancestor+data])
            equal(actual_output[:,2*data+ancestor], output)
    energies = config["energies"]
    payment = [2*energies["C"]-energies["N"], energies["N"], 2*energies["C"]-energies["N"]]
    bank = [config["initial_work"]]
    for paid in payment:
        bank.append(bank[-1]-paid)
    assert min(bank) >= 0 and energies["N"]+bank[0] == 4*energies["C"]+bank[-1]
    plus = sector(1)[:, 1]
    minus = sector(-1)[:, 1]
    # Independent pointer overlap removes interference between the two ancestral words.
    joint_conjugation = np.kron(X, X)
    fringes = []
    for overlap in config["probe_visibility_overlaps"]:
        mixed = (1+overlap)*np.outer(plus, plus)/2 + (1-overlap)*np.outer(minus, minus)/2
        visibility = np.trace(mixed @ joint_conjugation).real
        equal(visibility, overlap)
        fringes.append([overlap, round(float(visibility), 8)])
    previous = json.loads((HERE/config["threshold_reference"]).read_bytes())
    return {"pair_orientations_by_ancestor": ["01","10"], "work_paid": payment, "bank": bank,
            "character_space_dimensions_for_one_to_five_pairs":[2**(n-1) for n in range(1,6)],
            "rest_energy_of_four_proton_species_GeV": round(4*previous["mass_GeV"], 11),
            "charge_even_fringe_vs_real_environment_overlap": fringes,
            "exact_columns_of_input_transferred_for_each_sector": 2,
            "joint_data_and_unrestricted_ancestor_columns_preserved": 4}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = main(json.loads((HERE/"inputs.json").read_bytes()))
    wire = json.dumps(result, indent=2) + "\n"
    target = HERE/"results.json"
    if parser.parse_args().check:
        assert json.loads(target.read_bytes()) == result
    else:
        target.write_text(wire, encoding="utf-8")
    print("1954 primary " + hashlib.sha256(wire.encode()).hexdigest()[:12])
