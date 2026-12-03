"""Which-route information in the actual compensating stores on the 4-by-1 strip."""
import argparse
import hashlib
from itertools import combinations
import json
from math import pi
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def route(turn):
    lower = [int(x < turn) for x in range(4)]
    upper = [1 - x for x in lower]
    vertical = [int(x == turn) for x in range(5)]
    return np.array(lower + upper + vertical)


def block_labels(measured):
    return [tuple(row[i] for i in measured) for row in PARITIES]


def max_distinct():
    counts = []
    for n in range(5):
        counts.append(max(len(set(block_labels(indices))) for indices in combinations(range(13), n)))
    return counts


ROUTES = np.array([route(t) for t in range(5)])
DELTA = ROUTES - ROUTES[0]
PARITIES = DELTA % 2


def evolve(t):
    h = np.diag(np.ones(4), 1) + np.diag(np.ones(4), -1)
    values, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j * values * t)) @ vectors.T


def bridge():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    thermal = json.loads((HERE / inputs["thermal_model"]).read_text(encoding="utf8"))
    pulse = json.loads((HERE / inputs["path_calibration"]).read_text(encoding="utf8"))
    assert inputs["local_receiver"] == [4, 1, 0] and pulse["uniform_hopping_in_units_g"] == [1]*4
    cap = thermal["finite_edge_limit"]
    b0 = 2*cap-1
    for m in range(1-cap, cap):
        banks = b0 - (m + DELTA)**2 + m*m
        assert np.min(banks) >= 0 and np.max(banks) <= 2*b0
        assert np.array_equal((b0-banks) % 2, PARITIES)
    assert np.array_equal(PARITIES[:, :4], ROUTES[:, :4])
    assert max_distinct() == [1, 2, 3, 4, 5]

    # A legal correlated background: a single thermal component and its reflected circulation.
    # This is a stress test of the universal assertion, not a sample of the full Gibbs ensemble.
    central = ROUTES[0]
    circle = ROUTES[1]-central
    reverse_circle = ROUTES[4]-ROUTES[3]
    for m in [central+3*circle-2*reverse_circle, central-3*circle+2*reverse_circle]:
        n = m + DELTA
        b = b0 + m*m - n*n
        assert len(set(tuple(row) for row in b)) == 5
        assert np.array_equal(b+n*n,np.broadcast_to(b0+m*m,b.shape))
        assert np.array_equal((b0-b)%2,PARITIES)

    unitary = evolve(pi*pulse["phase_echo_half_time_over_pi"])
    phase = np.diag([(-1)**j for j in range(5)])
    assert np.max(abs(unitary @ phase @ unitary - phase)) < 1e-13
    amplitude = unitary[:, 0]
    probs = abs(amplitude)**2
    state = np.outer(amplitude, amplitude.conj())
    cut = 1  # second horizontal edge, x=1
    digits = PARITIES[:, cut]
    left = probs[digits == 0].sum()
    right = 1-left
    offblock = digits[:, None] != digits[None, :]
    echo = unitary @ phase
    registered = {}
    for overlap in (0, 0.5, 1):
        reduced = state * np.where(offblock, overlap, 1.)
        returned = (echo@reduced@echo.conj().T)[0, 0].real
        expected = left**2 + right**2 + 2*left*right*overlap
        assert abs(returned-expected) < 1e-13
        registered[str(overlap)] = round(float(returned), 10)

    # Reading an orthogonal external page in the complementary basis and feeding its result back.
    mask = np.diag(1-2*digits)
    for operator in [np.eye(5), mask]:
        readout = operator/np.sqrt(2)
        recovery = operator @ readout
        assert np.allclose(recovery, np.eye(5)/np.sqrt(2))
    entangled = np.eye(5).reshape(-1)/np.sqrt(5)
    only_first_half = np.kron(np.diag(1-digits),np.eye(5))@entangled
    only_second_half = np.kron(np.diag(digits),np.eye(5))@entangled
    f = sum(abs(entangled.conj()@vec)**2 for vec in (only_first_half,only_second_half))
    assert abs(f-13/25)<1e-13
    writing = evolve(pi)
    endpoint = np.diag(writing.conj().T @ np.diag([0.,0.,0.,0.,1.]) @ writing).real
    sensitivity = (1+endpoint[0]-endpoint[1])/2
    return {
        "base_store_in_half_K_units":b0,
        "maximum_distinct_address_classes_with_fixed_individual_store_pages":max_distinct(),
        "one_cut_ranks":[int(np.sum(digits==0)),int(np.sum(digits==1))],
        "cut_at_pi_over_two_probabilities":[round(float(left),10),round(float(right),10)],
        "echo_given_record_overlap":registered,
        "equal_prior_source_guess_at_pi_without_or_with_final_store_measurement":round(float(sensitivity),10),
        "passive_half_of_maximally_entangled_input_best_return_after_one_irretrievable_page":round(float(f),10),
        "best_entanglement_fidelity_if_all_stores_lost":0.2,
        "eraser_outcomes":[0.5,0.5],
        "background_tests":"all 91 levels per edge plus two explicit correlated strips; no factorization of thermal links"
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    serialized=(json.dumps(bridge(),indent=2,ensure_ascii=False)+"\n").encode()
    target=HERE/"independent_results.json"
    if checking:
        if json.loads(target.read_text(encoding="utf8"))!=json.loads(serialized):
            raise SystemExit("compensating-store certificate changed")
    else:
        target.write_bytes(serialized)
    print(hashlib.sha256(serialized).hexdigest()[:12])

