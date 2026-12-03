"""Two paid charge orientations implement phase feedback with an unnamed source."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
X = np.eye(2)[::-1]
Z = np.diag([1., -1.])
I = np.eye(2)


def actual_batch(cfg):
    birth_path = HERE / cfg["paid_tree"]
    birth = runpy.run_path(str(birth_path))
    seed = json.loads(birth_path.with_name("inputs.json").read_bytes())["seed"]
    gate = birth["birth_in_sign_basis"](seed)
    pair_basis = np.kron(gate, gate)
    stock_columns = pair_basis.conj().T @ birth["actual_carriers"](gate)
    np.testing.assert_allclose(np.kron(X, X) @ stock_columns, stock_columns @ X, atol=1e-13)
    detector_path = HERE / cfg["previous_detector"]
    detector = runpy.run_path(str(detector_path))
    three = detector["from_old_chain"](json.loads(detector_path.with_name("inputs.json").read_bytes()))
    # The two bunched outcomes are identical up to a scalar, and may be grouped.
    np.testing.assert_allclose(three[0], three[2], atol=1e-13)
    maps = [math.sqrt(2)*three[0], three[1]]
    rows = []
    for root_state in ([1, 1], [1, -1], [1, 0]):
        root = np.array(root_state)/np.linalg.norm(root_state)
        stock = stock_columns @ root
        marginal = stock.reshape(2,2) @ stock.reshape(2,2).conj().T
        # Array axes of input to each joined instrument are S1,Q1,S2,Q2.
        encoding = np.kron(np.eye(4), stock[:,None]).reshape(2,2,2,2,4).transpose(0,2,1,3,4).reshape(16,4)
        odds = []
        for b1, b2 in itertools.product(range(2), repeat=2):
            received = np.kron(maps[b1], maps[b2]) @ encoding
            expected_source_phase = np.kron(Z if b1 else I, Z if b2 else I)
            prob = np.linalg.norm(received[:,0])**2
            scalar = np.trace(expected_source_phase @ received)/4
            np.testing.assert_allclose(received, scalar*expected_source_phase, atol=1e-13)
            assert np.isclose(prob, abs(scalar)**2)
            # Native pair pulses, axes borrowed R then the two material targets.
            poles = np.array(list(itertools.product([1.,-1.], repeat=3)))
            angle = math.pi/2*poles[:,0]*(b1*poles[:,1]+b2*poles[:,2])
            corrected = np.diag(np.exp(-1j*angle)) @ np.kron(I,received)
            expected = scalar*(-1j)**(b1+b2)*np.kron(Z if b1^b2 else I, np.eye(4))
            np.testing.assert_allclose(corrected, expected, atol=1e-13)
            odds.append(prob)
        np.testing.assert_allclose(sum(odds), 1, atol=1e-13)
        rows.append(dict(root=root_state, branch_00_01_10_11=odds,
                         reference_bell_return=odds[0]+odds[3],
                         one_stock_purity=np.trace(marginal @ marginal).real))
    np.testing.assert_allclose([row["reference_bell_return"] for row in rows], [1,0,.5],atol=1e-13)
    return rows


def geometry(cfg):
    rows = []
    signs = np.array([1.,-1.])
    for r in cfg["separations_in_rod_lengths"]:
        left = np.array([[0., .5, 0.], [0., -.5, 0.]])
        right = left + [r, 0., 0.]
        distances = np.linalg.norm(left[:,None]-right[None,:],axis=2)
        energy = signs @ (1/distances) @ signs
        expected = 2*(1/r-1/math.hypot(r,1))
        assert np.isclose(energy, expected)
        perpendicular = np.array([[r,0.,.5],[r,0.,-.5]])
        assert abs(signs @ (1/np.linalg.norm(left[:,None]-perpendicular[None,:],axis=2)) @ signs) < 1e-13
        rows.append(dict(separation=r, interaction_in_Q=energy, half_turn_time_hbar_over_Q=math.pi/(2*energy)))
    d1, d2 = cfg["phase_errors_rad"]
    poles = np.array(list(itertools.product([1.,-1.],repeat=3)))
    phases = np.exp(-1j*poles[:,0]*(d1*poles[:,1]+d2*poles[:,2]))
    assert np.isclose(abs(np.mean(phases))**2,(math.cos(d1)*math.cos(d2))**2)
    return dict(rows=rows, joint_worst_fidelity=math.cos(abs(d1)+abs(d2))**2,
                maximally_entangled_process_fidelity=abs(np.mean(phases))**2)


def verify_reachability():
    # Pair pulses on a connected path generate every even mask, also on entangled inputs.
    sites = 5
    generated = {0}
    for i in range(sites-1):
        edge = (1 << i) | (1 << (i+1))
        generated |= {mask ^ edge for mask in generated}
    assert generated == {m for m in range(2**sites) if m.bit_count()%2 == 0}
    return len(generated)


def plain(obj):
    if isinstance(obj, dict):
        return {k: plain(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [plain(v) for v in obj]
    if isinstance(obj, (np.floating,float)):
        return round(float(obj), 12) or 0.
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    result = plain(dict(two_registered_births=actual_batch(cfg), coulomb_dipoles=geometry(cfg),
                        allowed_masks_on_five_sites=verify_reachability()))
    wire = (json.dumps(result, indent=2)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise ValueError("1974 main check changed")
    else:
        path.write_bytes(wire)
    print("1974 verified", hashlib.sha256(wire).hexdigest()[:12])
