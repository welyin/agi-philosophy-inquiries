"""Compose the original physical birth and first detection, then verify the sampler."""

import argparse
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
SEED = HERE.parents[2] / "猜想/知行闭环的分化与物质生成猜想/闭环分化验证"
sys.path.insert(0, str(SEED))
import quantum_recursive_ports as ports
from quantum_recursive_lineage import all_shapes, tree_code, Y
from quantum_split_retry import clock_blocks

I = np.eye(2)
Z = np.diag([1., -1.])
J = -1j * Y


def equal(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)


def original():
    zero, spare = I[:, :1], np.eye(4)[:, :1]
    birth = ports.ROUTER @ np.kron(zero, np.kron(ports.V @ ports.READY, spare))
    equal(birth[:16], 0)
    ready_children = np.kron(ports.READY, ports.READY)
    code = ready_children.T @ birth[16:]
    equal(ready_children @ code, birth[16:])
    equal(code, ports.ENCODE)
    swap = np.eye(4)[[0, 2, 1, 3]]
    seed_window = np.kron(spare, np.kron(swap @ ports.READY, spare))
    flags = (clock_blocks(ports.V)[0] @ seed_window).reshape(4, 16, 2)
    equal(flags[[1, 3]], 0)
    survivor = []
    for b, flag in enumerate((2, 0)):
        read = flags[flag]
        equal(read.conj().T @ read, np.diag([1-b,b]))
        joint = np.einsum("sp,lpq->lsq", read, code.reshape(2,2,2))
        drift = np.einsum("s,lsq->lq", read[:,b].conj(), joint)
        equal(joint, np.einsum("s,lq->lsq", read[:,b], drift))
        equal(drift, (I if b == 0 else J)/np.sqrt(2))
        survivor.append(drift)
    return code, survivor


def shape_tests(code):
    cases = 0
    for n in range(2, 6):
        for shape in all_shapes(n):
            encoding, signs = tree_code(shape, code)
            full = encoding.reshape((2,)*n + (2,))
            for kept in range(n):
                read = [j for j in range(n) if j != kept]
                for bits in product((0, 1), repeat=len(read)):
                    indices = dict(zip(read, bits))
                    actual = full[tuple(indices.get(j,slice(None)) for j in range(n))]
                    phase = np.prod([(1j*signs[j])**b for j,b in indices.items()])
                    frame = I if signs[kept] == 1 else Z
                    expected = phase * frame @ np.linalg.matrix_power(Y,sum(bits)) / np.sqrt(2**(n-1))
                    equal(actual,expected)
                    cases += 1
    return cases


def completion(odd, slots, mask):
    # Actual first success probabilities. A mandatory blind-to-parity first
    # step makes the cutoff success independent of every earlier label.
    if not odd and not mask:
        return F(1)
    if slots == 0:
        return F(0)
    return sum(completion(odd^b,slots-1,False) for b in (0,1))/2


def run():
    code, kraus = original()
    cases = shape_tests(code)
    for bits in product((0,1), repeat=7):
        state = I
        for b in bits:
            state = kraus[b] @ state
        equal(state.conj().T @ state, I/2**7)
        if sum(bits)%2:
            # Two unsuccessful correctors then an actual successful birth.
            state = kraus[1] @ kraus[0] @ kraus[0] @ state
        # Test equality of channels including all coherences, not just purity.
        equal(state, np.trace(state)*I/2)
    k = CFG["bounded_sampler"]["blocks"]
    length = CFG["bounded_sampler"]["recovery_slots"]
    weights = [F() for _ in range(7)]
    for rejected in range(k):
        for word in range(7):
            odd = (rejected + word.bit_count())%2
            weights[word] += F(1,8**(rejected+1))*completion(odd,length,True)
    success = (1-F(1,8**k))*(1-F(1,2**length))
    assert weights == [success/7]*7
    assert (weights[1]+weights[2])/sum(weights) == F(2,7)
    even_rejects = F(7,8)/(1-F(1,64))
    odd_frame = even_rejects*F(3,7)+(1-even_rejects)*F(4,7)
    assert odd_frame == F(4,9)
    for m in range(1,9):
        pending = sum(1-completion(sum(b)%2,length,False)
                      for b in product((0,1),repeat=m))/2**m
        assert pending == F(1,2**(length+1))
    # Existing material equilibration requires independent Gibbs populations.
    target = json.loads((HERE / CFG["target_contact"]).read_bytes())
    four, six = target["boundary_sector_dimensions"]
    assert target["reference_sector_probabilities"] == ["1/2","1/2"]
    assert (weights[1]+weights[2])/success == F(four,four+six)
    return {
        "old_physical_birth_router_and_first_window_replayed": True,
        "different_tree_kept_port_bitstring_checks": cases,
        "fixed_bitstring_physical_recovery_channel_checks": 128,
        "block_acceptance": "7/8",
        "mean_births_for_uniform_seven": "24/7",
        "odd_frame_probability_at_seven_label": str(odd_frame),
        "mean_extra_births_for_actual_ancestor_return":str(2*odd_frame),
        "mean_total_births_in_this_rule":str(F(24,7)+2*odd_frame),
        "supply_excited_selection_probability": "2/7",
        "fixed_cap_block_count_and_return_slots":[k,length],
        "fixed_cap_full_success":str(success),
        "fixed_cap_joint_success_for_each_seven_label":str(weights[0]),
        "fixed_raw_bitstring_length_positive_unmasked_return_failure":str(F(1,2**(length+1))),
    }


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=run()
    payload=(json.dumps(values,indent=2,ensure_ascii=False)+"\n").encode()
    results=HERE / "results.json"
    if args.check:
        if json.loads(results.read_bytes()) != values:
            raise SystemExit("1824 results differ")
    else:
        with results.open("xb") as handle:
            handle.write(payload)
    print("1824 PASS",hashlib.sha256(payload).hexdigest()[:12])
