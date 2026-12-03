"""Replay the directed-edge identity and the paid one-ticket complement test."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def special_unitary(dim, rng):
    raw = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    unitary, _ = np.linalg.qr(raw)
    unitary[:, 0] /= np.linalg.det(unitary)
    return unitary


def exterior(unitary, degree):
    subsets = list(itertools.combinations(range(len(unitary)), degree))
    if degree == 0:
        return np.ones((1, 1), dtype=complex)
    return np.array([[np.linalg.det(unitary[np.ix_(left, right)])
                      for right in subsets] for left in subsets])


def complement(dim, degree):
    a = list(itertools.combinations(range(dim), degree))
    b = list(itertools.combinations(range(dim), dim - degree))
    q = np.zeros((len(b), len(a)))
    for col, indices in enumerate(a):
        tail = tuple(i for i in range(dim) if i not in indices)
        inversions = sum(x > y for x in indices for y in tail)
        q[b.index(tail), col] = (-1) ** inversions
    return q


def directed_kernels():
    rng = np.random.default_rng(2505)
    samples = [np.kron(special_unitary(3, rng), special_unitary(2, rng))
               for _ in range(3)]
    for k in range(7):
        forward = [exterior(u, k) for u in samples]
        reverse = [exterior(u.conj().T, 6 - k) for u in samples]
        q = complement(6, k)
        for a, b in zip(forward, reverse):
            np.testing.assert_allclose(b, q @ a.T @ q.T, atol=3e-13)
        for i, x in enumerate(forward):
            for j, y in enumerate(forward):
                np.testing.assert_allclose(np.vdot(y, x),
                                           np.vdot(reverse[j], reverse[i]), atol=3e-13)
    return {"degrees_checked": list(range(7)), "noncommuting_group_points": len(samples),
            "same_directed_link_density_for_all_k": True,
            "unequal_optional_color_prices": {"3": 2, "bar3": 5},
            "k1_forward_and_reverse_complement_same_color_price": [2, 2]}


def design(dim):
    rays = [(ray, 1 / (dim * (dim + 1))) for ray in np.eye(dim, dtype=complex)]
    phases = np.exp(2j * np.pi * np.arange(3) / 3)
    for tail in itertools.product(phases, repeat=dim - 1):
        v = np.array((1, *tail)) / np.sqrt(dim)
        rays.append((v, dim / ((dim + 1) * 3 ** (dim - 1))))
    return rays


def swap(dim):
    return np.eye(dim * dim).reshape(dim, dim, dim, dim).transpose(1, 0, 2, 3).reshape(dim**2, dim**2)


def verify_design(dim):
    rays = design(dim)
    second = np.zeros((dim**2, dim**2), complex)
    first = np.zeros((dim, dim), complex)
    for ray, weight in rays:
        pair = np.kron(ray.conj(), ray.conj())
        second += weight * np.outer(pair, pair.conj())
        first += weight * np.outer(ray, ray.conj())
    np.testing.assert_allclose(first, np.eye(dim) / dim, atol=1e-13)
    analytic = (np.eye(dim**2) + swap(dim)) / (dim * (dim + 1))
    np.testing.assert_allclose(second, analytic, atol=1e-13)
    return second


def spare_packet_test(ray, split):
    # Axes 0,1 are the input; 2,3 are the selected ticket of the six packet.
    # Axis 4 indexes the signed five-ticket basis, so the packet is an EPR sum.
    state = (ray[:, None, None] * np.eye(6)[None, :, :] / np.sqrt(6)).reshape(3, 2, 3, 2, 6)
    if split:
        state = (state + state.swapaxes(0, 2)) / 2
        state = (state + state.swapaxes(1, 3)) / 2
    else:
        state = (state + state.transpose(2, 3, 0, 1, 4)) / 2
    amplitudes = state.reshape(36, 6)
    five = amplitudes.T @ amplitudes.conj()
    accept = np.trace(five).real
    # A separate, identically prepared ticket is combined with the returned five.
    joint_click = np.vdot(ray.conj(), five @ ray.conj()).real / 6
    return accept, joint_click


def main():
    moment = {d: verify_design(d) for d in (2, 3, 6)}
    prod = np.kron(moment[3], moment[2])
    for mat, optimum in [(moment[6], 2/7), (prod, 1/3)]:
        assert abs(6 * np.linalg.eigvalsh(mat)[-1] - optimum) < 2e-13
    rays = design(6)
    product_rays = [(np.kron(x, y), a*b) for x, a in design(3) for y, b in design(2)]
    tests = {}
    for name, ensemble, split, success, fidelity in [
        ("general", rays, False, 7/12, 2/7),
        ("separate_factors", product_rays, True, 1/2, 1/3)
    ]:
        accept_sum = 0.0
        click_sum = 0.0
        for ray, weight in ensemble:
            accept, click = spare_packet_test(ray, split)
            np.testing.assert_allclose([accept, click / accept],
                                       [success, fidelity / 6], atol=1e-13)
            accept_sum += weight * accept
            click_sum += weight * click
        tests[name] = {"distinct_challenge_rays": len(ensemble),
                       "output_accept_per_equipped_start": round(accept_sum, 12),
                       "sharp_complement_overlap_given_accept": round(fidelity, 12),
                       "six_ticket_click_given_accept": round(click_sum / accept_sum, 12),
                       "joint_accept_and_click_per_equipped_start": round(click_sum, 12)}
    return {"round": 2505, "directed": directed_kernels(), "preparation_tests": tests,
            "ideal_classically_described_five_plus_matched_one_click": round(1/6, 12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(main(), ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if args.check:
        if json.loads(target.read_bytes()) != json.loads(data):
            raise SystemExit("independent result mismatch")
    else:
        target.write_bytes(data)
    print("2505 independent", hashlib.sha256(data).hexdigest()[:12])
