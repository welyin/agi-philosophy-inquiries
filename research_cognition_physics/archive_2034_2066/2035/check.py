"""Compile the role cycle and certify the two finite-dimensional delivery protocols."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import comb, sqrt
from pathlib import Path
import json
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=3e-12, rtol=0)


def cycle_and_weights():
    seed = runpy.run_path(str(HERE / "../../archive_1818_1854/1824/check.py"))
    birth, _ = seed["original"]()
    orientation = np.linalg.eigh(seed["Y"])[1]
    fill = runpy.run_path(str(HERE / "../../archive_2001_2033/2004/check.py"))["children"]
    assert fill(0, 0) == (1, 1) and fill(0, 1) == (2, 2)
    assert fill(1, 0) == (3, 2)
    # Before regrouping the real wire order is C1 B1 C2 B2.
    # Inverse birth consumes B2 B1; output order is O, C1, C2.
    four = (np.kron(birth, birth) @ birth).reshape(2, 2, 2, 2, 2)
    reordered = four.transpose(3, 1, 0, 2, 4).reshape(4, 8)
    cycle = (birth.conj().T @ reordered).reshape(8, 2)
    columns = []
    for bit in (0, 1):
        a = orientation[:, bit]
        b = orientation[:, 1-bit]
        columns.append(np.kron(a, np.kron(a, b)))
    nominal = np.column_stack(columns)
    common = np.vdot(nominal[:, 0], cycle @ orientation[:, 0])
    close(cycle @ orientation, common * nominal)
    close(abs(common), 1)
    close(cycle.conj().T @ cycle, np.eye(2))

    n = CFG["dimension"] + CFG["dimension"] % 2
    for count in (2, n):
        for w in range(count + 1):
            amplitudes = [[], []]
            for bits in product((0, 1), repeat=count):
                if sum(bits) != w:
                    continue
                for root in (0, 1):
                    amp = np.prod([(-1j if bit != root else 1)/sqrt(2)
                                   for bit in bits])
                    amplitudes[root].append(amp)
            plus = np.array(amplitudes[1])
            minus = np.array(amplitudes[0])
            close(plus, plus[0])
            close(minus, (-1)**(w-count//2)*plus)
            close(np.vdot(plus, plus), comb(count, w)/2**count)
    return n


def binary_production(d, trials):
    m = (d-1).bit_length()
    size = 2**m
    cutoff = Fraction(2**trials, 1)
    accepted = sum(comb(trials, k) for k in range(m, trials+1))
    odd_frame = sum(comb(trials, k) for k in range(m, trials+1)
                    if (trials-k) % 2)
    p = accepted / cutoff * Fraction(d, size)
    p_odd = odd_frame / cutoff * Fraction(d, size)
    budget = CFG["optional_cleanup_blocks"]
    half = np.array([[1, -1j], [-1j, 1]], complex)/sqrt(2)
    U = np.ones((1, 1))
    for _ in range(m):
        U = np.kron(U, half)
    pairing = np.diag([1/sqrt(d)]*d + [0.]*(size-d))
    rotated = U @ pairing @ U.conj().T
    equal_word = np.linalg.norm(np.diag(rotated))**2
    mixed = np.sum(abs(U[:, :d])**4)/d
    close(equal_word, d/size)
    close(mixed, 1/size)
    return {
        "number_of_dual_rail_blocks_kept": m, "attempted_blocks": trials,
        "paid_C_pairs_per_fixed_batch": 2*trials,
        "ready_before_return_correction": str(p),
        "ready_with_odd_root_frame": str(p_odd),
        "ready_and_root_restored_without_external_phase_by_cutoff": str(p-p_odd/2**budget),
        "mean_C_pairs_until_ready_with_tracked_or_corrected_frame": str(Fraction(4*m*size,d)),
        "conditional_balanced_readouts": [str(Fraction(d,size)),str(Fraction(1,size))],
        "ready_and_equal_words_with_corrected_frame": [str(p*Fraction(d,size)),str(p/size)]
    }


def steering_test(d, n):
    weights = np.array(CFG["single_rail_target_weights"], dtype=float)
    assert len(weights) == d and min(weights) > 0
    rho = weights / sum(weights)
    angle = np.arange(d)
    fourier = np.exp(2j*np.pi*np.outer(angle,angle)/d)/sqrt(d)
    # Same success-state amplitude matrix; choose two instruments afterwards.
    psi = np.diag(np.sqrt(rho))
    selected_mass = []
    for analyzer in (np.eye(d), fourier):
        columns = psi @ analyzer.conj()
        close(columns @ columns.conj().T, np.diag(rho))
        selected_mass.append([round(float(v), 12) for v in
                              (abs(columns)**2).sum(axis=0)])
    # Parseval rank-one, overcomplete POVM from a (d+1)-mode physical dilation.
    k = d+1
    frame = np.exp(2j*np.pi*np.outer(np.arange(k),np.arange(d))/k)/sqrt(k)
    close(frame.conj().T @ frame, np.eye(d))
    samples = psi @ frame.T
    close(samples @ samples.conj().T, np.diag(rho))
    close(np.sum(abs(samples)**2, axis=0), np.ones(k)/k)
    # Complex phase coherence in a selected Fourier member, compared to dephasing.
    probe = np.ones(d, complex)/sqrt(d)
    coherent = d * abs(np.vdot(probe, (psi @ fourier.conj())[:,0]))**2
    dephased = float(np.vdot(probe, rho*probe).real)
    close(dephased, 1/d)
    close(coherent, sum(np.sqrt(rho))**2/d)
    filter_rate = Fraction(sum(CFG["single_rail_target_weights"]),
                           d*max(CFG["single_rail_target_weights"]))
    # Retired data positions are known empty after acceptance (n-d of them).
    # Each further two-pair trial at w=0 supplies two extra empty tracks at each end.
    extras = max(0, d-(n-d))
    prep_blocks = (extras+1)//2
    base = Fraction(d,2**n)*Fraction(1,4)**prep_blocks*filter_rate
    frame_exponent = 1-n//2-prep_blocks
    return {
        "even_number_of_pairs": n, "linear_rail_success": str(Fraction(d,2**n)),
        "rho_filter_given_pair": str(filter_rate),
        "root_ready_pair_and_filter_given_added_empty_rails": str(Fraction(d,2**n)*filter_rate),
        "extra_blocks_required_to_fire_w0_on_this_fixed_schedule": prep_blocks,
        "raw_C_pairs_for_full_five_mode_run": n+2*prep_blocks,
        "complete_source_filter_and_restored_frame_for_d5": str(base),
        "root_relative_sign_for_full_run": (-1)**(frame_exponent % 2),
        "two_ensemble_choice_probabilities": selected_mass,
        "third_POVM_outcomes": k, "third_POVM_each_probability": str(Fraction(1,k)),
        "held_out_equal_superposition_probability_after_Fourier_zero":
            [round(float(coherent), 12), round(dephased, 12)],
        "full_run_Fourier_zero_and_held_readout":
            [round(float(base/d)*float(coherent), 12), str(base/(d*d))]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    n = cycle_and_weights()
    d = CFG["dimension"]
    result = {"binary_code": binary_production(d, CFG["two_pair_blocks"]),
              "linear_rail_steering": steering_test(d,n)}
    encoded = (json.dumps(result, indent=2, ensure_ascii=False)+"\n").encode()
    path = HERE/"results.json"
    if args.check:
        if path.read_bytes() != encoded:
            raise SystemExit("Source or cross-dimensional result changed")
    else:
        path.write_bytes(encoded)
    print("2035 main", sha256(encoded).hexdigest()[:12])


if __name__ == "__main__":
    main()
