"""Five-state exchange counts and a two-ray, rotated-screen optical check."""

import argparse
import hashlib
import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

import numpy as np


def population(high):
    return np.array([(1 - high) / 3] * 3 + [high / 2] * 2, dtype=float)


def exchange_counts(v, donor, efficiency):
    swap = np.eye(25).reshape(5, 5, 5, 5).transpose(0, 1, 3, 2).reshape(25, 25)
    u = np.sqrt(1 - efficiency) * np.eye(25) + 1j * np.sqrt(efficiency) * swap
    np.testing.assert_allclose(u.conj().T @ u, np.eye(25), atol=1e-14)
    incoming = np.kron(population(v), population(donor))
    final = u @ np.diag(incoming) @ u.conj().T
    receiver = np.trace(final.reshape(5, 5, 5, 5), axis1=1, axis2=3)
    np.testing.assert_allclose(receiver, np.diag(population(1 / 5)), atol=1e-14)
    counts = {x: 0.0 for x in (-1, 0, 1)}
    for i, j in product(range(25), repeat=2):
        p = float(incoming[i] * abs(u[j, i]) ** 2)
        if p == 0:
            continue
        r, s = divmod(i, 5)
        r_end, s_end = divmod(j, 5)
        x = int(r_end >= 3) - int(r >= 3)
        n_right = int(r_end >= 3) + int(r < 3)
        n_left = int(s_end >= 3) + int(s < 3)
        assert (n_right, n_left) == (1 + x, 1 - x)
        counts[x] += p
    result = [Q(p).limit_denominator(10000) for p in counts.values()]
    np.testing.assert_allclose(list(counts.values()), [float(p) for p in result])
    return result


def normalized_area(n, two_packet_factor=2):
    # Free propagation for one affine length after a momentum kick,
    # applied to two initially parallel, displaced rays in a rotated screen.
    rotation = np.array([[3, -4], [4, 3]]) / 5
    tidal = rotation @ np.diag([1 / 6, 1 / 9]) @ rotation.T
    identity = np.eye(2)
    zero = np.zeros((2, 2))
    drift = np.block([[identity, identity], [zero, identity]])
    rays = np.vstack([identity, zero])

    def propagated_area(strength):
        kick = np.block([[identity, zero], [-strength * tidal, identity]])
        frame = (drift @ kick @ rays)[:2]
        value = np.linalg.det(frame)
        assert np.all(np.linalg.eigvalsh(frame) > 0)
        return value

    ratio = propagated_area(two_packet_factor if n == 2 else n) / propagated_area(1)
    return Q(ratio).limit_denominator(100000)


def observable(law, two_packet_factor=2):
    mean_area = Q(0)
    asymmetry = Q(0)
    for x, p in zip((-1, 0, 1), law):
        right = normalized_area(1 + x, two_packet_factor)
        left = normalized_area(1 - x, two_packet_factor)
        mean_area += p * (left + right) / 2
        asymmetry += p * (left - right) / 2
    return mean_area, asymmetry


def main():
    a = exchange_counts(1 / 7, 1 / 5, 1)
    b = exchange_counts(1 / 7, 9 / 35, 0.5)
    assert a == [Q(4, 35), Q(5, 7), Q(6, 35)]
    assert b == [Q(13, 245), Q(41, 49), Q(27, 245)]
    joint_a, odd_a = observable(a)
    joint_b, odd_b = observable(b)
    assert joint_a == Q(1) + Q(1, 140)
    assert joint_b == Q(1) + Q(1, 245)
    assert joint_a - joint_b == Q(3, 980)
    assert odd_a == odd_b == Q(13, 700)
    # Saturation at one packet retains both calibrated 0/1 values but
    # violates the double-packet law. Count and receiver data are unchanged.
    plateau_gap = observable(a, 1)[0] - observable(b, 1)[0]
    assert plateau_gap == Q(3, 140)
    record = {
        "signed_counts_a_minus_zero_plus": [str(x) for x in a],
        "signed_counts_b_minus_zero_plus": [str(x) for x in b],
        "receiver_population_after": "1/5",
        "two_aperture_even_gap": str(joint_a - joint_b),
        "odd_readout_both": str(odd_b),
        "even_gap_if_optics_saturates_at_one_packet": str(plateau_gap),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    destination = Path(__file__).with_name("independent_results.json")
    if arguments.check:
        if destination.read_bytes() != payload:
            raise SystemExit("2630 independent results differ")
    else:
        destination.write_bytes(payload)
    print("2630 independent", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
