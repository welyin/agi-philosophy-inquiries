"""Convex finite flight, tagged returns and two receipts from the same daughter."""

import argparse
from fractions import Fraction as F
import hashlib
import importlib.util
from itertools import product
import json
import math
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent


def read_old_module(name, location):
    spec = importlib.util.spec_from_file_location(name, location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def birth_decoder_check():
    """Both old birth columns; control the physical sibling swap without reading the anchor."""
    old = HERE.parent/"../archive_1930_1965/1957"
    no_cache = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        reference = read_old_module("archived_tree_1957", old/"check.py")
        seed = json.loads((old/"inputs.json").read_text(encoding="utf-8"))["seed"]
        sys.path.insert(0, str(reference.SOURCES))
        try:
            original = read_old_module("archived_birth", reference.SOURCES/(seed+".py"))
        finally:
            sys.path.pop(0)
    finally:
        sys.dont_write_bytecode = no_cache
    basis = np.array([[1, 1], [1j, -1j]])/np.sqrt(2)
    gate = np.kron(basis,basis).conj().T @ original.ENCODE @ basis
    mixer = basis.conj().T @ np.diag([1,np.exp(1j*math.pi/3)]) @ basis
    for depth in range(1, 5):
        phase = np.exp(1j*depth*math.pi/6)
        for g in (0, 1):
            original_state = reference.native_tree(depth, gate, mixer, np.eye(2)[g])
            wanted = np.zeros_like(original_state)
            decoded = np.zeros_like(original_state)
            mask = 2**depth-1
            for i, j in np.argwhere(np.abs(original_state)>1e-12):
                left = int(i)&mask
                right = int(j)&mask
                if g:
                    left, right = right, left
                decoded[(g<<depth)|left, ((1-g)<<depth)|right] += original_state[i,j]
            for word in range(1<<depth):
                k=word.bit_count()
                wanted[(g<<depth)|(word^mask),((1-g)<<depth)|word] = (
                    phase * (np.sqrt(3)/2)**(depth-k) * (-0.5j)**k)
            assert np.max(np.abs(wanted-decoded)) < 1e-12
    # Matching both input columns with the same phase proves equality on a spectator.
    return True


def latch_holdout(count, odd_prob, slots=28, total=7):
    rows = {}
    for n in (1, 2):
        inward = odd_prob/2
        n_probability = math.comb(count,n)*inward**n*(1-inward)**(count-n)
        total_probability = math.comb(slots+n,total)*(1/4)**total*(3/4)**(slots+n-total)
        omega_closed = math.comb(slots,total)
        omega_open = math.comb(slots+n,total)
        open_probability = omega_open/(omega_open+omega_closed)
        rows[str(n)] = {
            "odds_at_equilibrium": str(F(omega_open,omega_closed)),
            "mean_received_face_quanta_given_open": str(F(n*total,slots+n)),
            "all_ready_n_total_and_open_rate_given_blind_latch_arm": round(n_probability*total_probability*open_probability,11)}
    return rows


def markov_receipts(length, p, eta):
    # Born weights of actual two-point energy readouts on independent load bits.
    law = {}
    for start in (0, 1):
        paths = {(start, ()): [1-p, p][start]}
        for _ in range(length):
            fresh = {}
            for (state, jumps), mass in paths.items():
                for bath in (0, 1):
                    prior = mass * [1-p, p][bath]
                    for moved, prob in [(False, 1-eta), (True, eta)]:
                        after = bath if moved else state
                        branch = (after, jumps + (state-after,))
                        fresh[branch] = fresh.get(branch, F(0)) + prior*prob
            paths = fresh
        for (end, jumps), mass in paths.items():
            assert sum(jumps) == start-end
            law[jumps] = law.get(jumps, F(0)) + mass
    return law


def quantum_check(p, eta):
    c, s = math.sqrt(1-float(eta)), math.sqrt(float(eta))
    exchange = np.eye(4, dtype=complex)
    exchange[1:3, 1:3] = [[c, 1j*s], [1j*s, c]]
    pair = np.array([math.sqrt(1-float(p)), 0, 0, -1j*math.sqrt(float(p))])
    rho = np.zeros((4, 4), complex)
    observed = {}
    # State ordering R,A,B1,B2; only local A and the current load evolve.
    for b1, b2 in product((0, 1), repeat=2):
        probability = float([1-p, p][b1]*[1-p, p][b2])
        vector = np.kron(pair, np.eye(4)[2*b1+b2]).reshape(2, 2, 2, 2)
        first = np.einsum("wxab,rabc->rwxc", exchange.reshape(2,2,2,2), vector)
        matrix = first.reshape(4, 4)
        rho += probability * matrix @ matrix.conj().T
        second = np.einsum("wyac,raxc->rwxy", exchange.reshape(2,2,2,2), first)
        for o1, o2 in product((0, 1), repeat=2):
            key = (o1-b1, o2-b2)
            observed[key] = observed.get(key, 0) + probability*np.linalg.norm(second[:, :, o1, o2])**2
    expected = markov_receipts(2, p, eta)
    assert max(abs(pr-expected.get(j, 0)) for j, pr in observed.items()) < 1e-12
    witness = sum(abs(rho[a, 3-a])**2 for a in range(4))
    assert abs(witness-2*p*(1-p)*(1-eta)) < 1e-12
    return witness


def geometry(d, radius, length, count, p, eta, witness):
    volume = length**3
    assert d+2*radius < length
    contact = 2*math.pi*radius**2*d/volume
    shared = math.pi*(4*radius+d)*(2*radius-d)**2/12 if d < 2*radius else 0
    odd = 2*(4*math.pi*radius**3/3-shared)/volume
    twice = (contact-odd)/2
    # Independent slicing by projected chord length l, dA = pi*l*dl/2.
    stop = min(d, 2*radius)
    repeated_by_chord = math.pi*(d*stop**2/4-stop**3/6)/volume
    assert abs(twice-repeated_by_chord)<1e-13
    class_probs = [1-odd-twice, odd, twice]
    moments = [sum(prob*k**j for k, prob in enumerate(class_probs)) for j in (1, 2)]
    ex, varx = count*moments[0], count*(moments[1]-moments[0]**2)
    e1, e2 = count*odd, count*twice
    variance_heat = 0
    for k, prob in enumerate(class_probs):
        law = markov_receipts(k, p, eta)
        variance_heat += count*prob*sum(pr*sum(jumps)**2 for jumps, pr in law.items())
    thermal_variance = float(p*(1-p))
    assert abs(variance_heat-2*thermal_variance*(float(eta)*ex-float(eta**2)*e2)) < 1e-12
    assert abs(2*ex-varx-ex**2/count-e1)<1e-12
    entropy = -float(p)*math.log(float(p))-float(1-p)*math.log(float(1-p))
    row = {key: round(float(value), 11) for key, value in {
        "mean_all_crossings": ex,
        "mean_final_split_originals": e1,
        "mean_returning_originals": e2,
        "variance_all_crossings": varx,
        "conditional_route_mean_pure_split_entropy_contact_off_nats": entropy*e1,
        "mean_split_originals_with_positive_receipt": e1*thermal_variance*float(eta),
        "variance_total_signed_load_heat_over_gap_squared": variance_heat,
        "incoming_outgoing_count_covariance": e2-ex**2/(4*count),
        "preassigned_same_orientation_twin_swap_signed_yield": (count//2)*odd**2*witness/2
    }.items()}
    row["latch_same_flight"] = latch_holdout(count, odd)
    return row


def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    n, radius, length = (cfg[k] for k in ["ready_pairs", "sphere_radius", "box_side"])
    p, eta = F(cfg["load_excitation_probability"]), F(cfg["contact_exchange_probability"])
    assert F(cfg["moving_member_excitation_probability"]) == p
    assert cfg["honest_thermal_loads_reserved"] == 2*n
    witness = quantum_check(p, eta)
    law = markov_receipts(2, p, eta)
    assert sum(pr*j[0]*j[1] for j, pr in law.items()) == -p*(1-p)*eta**2
    assert cfg["all_birth_pairs_including_load_purifications"] == 3*n
    assert cfg["latch_reservoir_slots"] == 2*n and cfg["latch_total_selected"] == 7
    return {"ancestral_static_energy_in_birth_units": 3+4*cfg["all_birth_pairs_including_load_purifications"],
            "both_original_birth_columns_verified_depths_1_to_4": birth_decoder_check(),
            "one_crossing_swap_witness_given_two_matched_pairs": round(witness, 11),
            "conditional_two_crossings_joint_heat_signs": {str(k):str(v) for k,v in sorted(law.items()) if v},
            "lengths": {str(d):geometry(d, radius, length, n, p, eta, witness) for d in cfg["flight_lengths"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(run(), indent=2, allow_nan=False) + "\n").encode()
    path = HERE/"results.json"
    if args.check or path.exists():
        if payload != path.read_bytes():
            raise SystemExit("results differ")
    else:
        with path.open("xb") as out:
            out.write(payload)
    print("2410 main", hashlib.sha256(payload).hexdigest()[:12])
