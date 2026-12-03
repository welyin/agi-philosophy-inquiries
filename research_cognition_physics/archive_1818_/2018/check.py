"""Two real return readers, a faithful finite memory probe and reuse without reset."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def equal(left, right):
    np.testing.assert_allclose(left, right, atol=1e-12, rtol=0)


def ratio(value):
    exact = Fraction(float(np.real(value))).limit_denominator(10**6)
    equal(float(exact), value)
    return str(exact)


def memory_blocks(joint, populations):
    """Kraus columns visible on the material after tracing out the returned memory."""
    blocks = joint.reshape(9, 2, 9, 2)
    return [np.sqrt(weight) * blocks[:, a, :, b]
            for b, weight in enumerate(populations) for a in range(2)]


def choi(kraus):
    return sum(np.outer(k.ravel(), k.ravel().conj()) / 9 for k in kraus)


def trace_memory(joint):
    return np.trace(joint.reshape(9, 2, 9, 2), axis1=1, axis2=3)


def main_result():
    old = runpy.run_path(str(HERE / CFG["previous_instrument"]))
    old["verify_cells"]()
    q, source, same, mixed = old["sources"]()
    equal(q, 3/8)
    equal(source, source[0, 0] * np.eye(9))
    equal(np.linalg.norm(source)**2, q**2)
    projs = old["P"]
    signs = CFG["sign_order"]
    for sign in signs:
        assert list(old["meter"](sign, True)) == CFG["proper_tags"][sign]
    equal(same, projs["plus"]/6)
    equal(mixed, np.eye(9)/9)
    t = Fraction(*CFG["full_support_bad_weight"])
    assert 0 < t < 1
    weights = [float(1-t), float(t)]
    mem_id = np.eye(2)
    mem_flip = mem_id[:, [1, 0]]
    unitary = {"plus": mem_flip, "minus": mem_id}
    good = {s: np.kron(projs[s], unitary[s]) for s in signs}
    equal(sum(k.conj().T @ k for k in good.values()), np.eye(18))

    # A second input/output memory basis tests all four operator blocks.
    had = np.array([[1, 1], [1, -1]])/np.sqrt(2)
    rot = np.array([[1, 1j], [1j, 1]])/np.sqrt(2)
    for s in signs:
        proj = projs[s]
        equal(choi(memory_blocks(good[s], weights)), choi([proj]))
        rotated = np.kron(np.eye(9), rot.conj().T) @ good[s] @ np.kron(np.eye(9), had)
        for block in memory_blocks(rotated, [1, 1]):
            equal(block, (np.vdot(proj, block)/np.vdot(proj, proj))*proj)
    # All matrix units, including off-diagonal memory entries. Tensoring by an
    # inert partner preserves this linear identity on arbitrary joint states.
    for i in range(18):
        for j in range(18):
            eij = np.zeros((18, 18))
            eij[i,j] = 1
            for s, k in good.items():
                equal(trace_memory(k @ eij @ k.conj().T),
                      projs[s] @ trace_memory(eij) @ projs[s])

    cycle = np.eye(3)[:, CFG["adaptive_first_packet_cycle"]]
    local = np.kron(cycle, np.eye(3))
    prior = np.kron(mixed, np.diag(weights))
    joint_signs = {}
    for s in signs:
        gate = np.kron(local if s == "plus" else np.eye(9), mem_id)
        for r in signs:
            k = good[r] @ gate @ good[s]
            probability = np.trace(k @ prior @ k.conj().T)
            joint_signs[s+"_"+r] = ratio(probability)
    assert list(joint_signs.values()) == ["5/12", "1/4", "0", "1/3"]

    addr = np.eye(3)[:, CFG["address_exchange"]]
    wrong = np.kron(addr, addr)
    raise_mem = np.outer(mem_id[:,1], mem_id[:,0])
    faulty = {s: np.kron(p, raise_mem) + np.kron(wrong @ p, raise_mem.T)
              for s, p in projs.items()}
    equal(sum(k.conj().T @ k for k in faulty.values()), np.eye(18))
    same_address = np.zeros(9)
    same_address[0] = 1
    equal(abs(np.vdot(same_address, wrong @ same_address)), 0)
    comparisons = {}
    for label, wt in [("first_pure", 0), ("second_pure", 1),
                      ("first_faithful", float(t)), ("second_faithful", float(1-t))]:
        by_sign = {}
        for s in signs:
            p = projs[s]
            out = memory_blocks(faulty[s], [1-wt, wt])
            effect = sum(k.conj().T @ k for k in out)
            equal(effect, p)
            rank = round(np.trace(p).real)
            reference = p.ravel()/np.sqrt(rank)
            jj = choi(out)
            fidelity = np.vdot(reference, jj @ reference)/np.trace(jj)
            returned = sum(abs(np.vdot(source, k @ source))**2 for k in out)
            equal(fidelity, 1-(8/9)*wt)
            equal(returned, q**4 * (rank/9)**2 * fidelity)
            by_sign[s] = {"tag_probability":ratio(np.trace(jj)),
                          "conditional_ideal_partner_projection":ratio(fidelity),
                          "signed_correct_work_and_both_returns_per_two_roots":ratio(returned)}
        # Independent fresh input each call, but the memory goes on untouched.
        next_memory = sum(np.trace((k @ np.kron(mixed, np.diag([1-wt,wt])) @ k.conj().T)
                                   .reshape(9,2,9,2),axis1=0,axis2=2)
                          for k in faulty.values())
        equal(next_memory, np.diag([wt, 1-wt]))
        comparisons[label] = by_sign
    return {"roots_eligible_per_two_ready":ratio(q**2),
            "preparation_and_double_reader_prefactor":ratio(q**4),
            "verified_source_and_tags":CFG["proper_tags"],
            "visible_dimension":9, "returned_memory_dimension":2,
            "material_memory_matrix_units_checked":18**2,
            "adaptive_joint_signs_given_eligible":joint_signs,
            "adaptive_plus_minus_per_two_roots":ratio(q**2/4),
            "hidden_flip":comparisons,
            "address_witness_first_second_error_faithful":[str(t),str(1-t)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(main_result(), indent=2)+"\n").encode()
    path = HERE / "results.json"
    if args.check:
        if data != path.read_bytes():
            raise SystemExit("2018 material, meter or reuse probabilities changed")
    else:
        path.write_bytes(data)
    print("2018", hashlib.sha256(data).hexdigest()[:12])
