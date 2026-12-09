"""Finite-strip transfer at zero energy and a local translation-breaking gate."""
import argparse
import json
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np


def transfer(k, width):
    """Start at the free outer site a1=1, b0=0; end with required seam g."""
    s, d = sin(k), cos(k) - 1
    a, previous_b = 1.0, 0.0
    norm_sq = 0.0
    for _ in range(width):
        b = (-s*a - previous_b)/d
        norm_sq += a*a + b*b
        next_a = s*b - d*a
        a, previous_b = next_a, b
    required_g = a / previous_b
    # Full normalized reflection eigenstate has 1/sqrt(2) on each strip.
    seam_weight = previous_b**2 / norm_sq
    outer_site = 1/sqrt(2*norm_sq)
    return required_g, seam_weight, outer_site


def ring_spectrum(length, width, seam, gate):
    """Independent real-space ring; no k block decomposition."""
    sites = 4*width
    diagonal = np.zeros((sites, sites))
    forward = np.zeros((sites, sites), dtype=complex)
    for base, eta in [(0, 1), (2*width, -1)]:
        for y in range(width):
            a = base + 2*y
            b = a+1
            diagonal[a, b] = diagonal[b, a] = -1
            if y+1 < width:
                diagonal[b, a+2] = diagonal[a+2, b] = 1
            forward[a, a], forward[b, b] = -0.5j*eta, 0.5j*eta
            forward[a, b] = forward[b, a] = 0.5
    diagonal[2*width-1, 2*width] = diagonal[2*width, 2*width-1] = seam
    h = np.kron(np.eye(length), diagonal).astype(complex)
    for x in range(length):
        here = slice(x*sites, (x+1)*sites)
        y = (x+1) % length
        there = slice(y*sites, (y+1)*sites)
        h[here, there] += forward
        h[there, here] += forward.conj().T
        value = gate*cos(2*pi*x/length)
        h[x*sites, x*sites] += value
        h[(x+1)*sites-1, (x+1)*sites-1] += value
    levels = np.linalg.eigvalsh(h)
    return np.sort(levels[np.argsort(abs(levels))[:4]])


def main():
    lo, hi = .37, .45
    for _ in range(54):
        k = (lo+hi)/2
        if transfer(k, 8)[0] > .4:
            hi = k
        else:
            lo = k
    k = (lo+hi)/2
    _, seam_prob, outer = transfer(k, 8)
    assert abs(k - .408957655) < 1e-9 and abs(seam_prob-.994133) < 1e-6
    length, perturb = 15, .001
    q = 2*pi/length
    cases = []
    for w in (2, 3, 4, 8):
        g, _, amp = transfer(q,w)
        cases.append({"width": w, "commensurate_seam": round(g, 12),
                      "first_order_half_splitting_per_gate": float(f"{amp/sqrt(2):.10g}")})
    g, _, amp = transfer(q, 2)
    at_zero = ring_spectrum(length, 2, g, 0)
    at_gate = ring_spectrum(length, 2, g, perturb)
    assert max(abs(at_zero)) < 1e-12
    assert max(abs(abs(at_gate)/perturb/(amp/sqrt(2))-1)) < .005
    return {"independent_zero_transfer": {"k": round(k, 12), "seam_probability": round(seam_prob, 12),
                "single_far_site_amplitude": float(f"{outer:.10g}")},
            "period": length, "two_outer_gates_same_cosine": cases, "gate_amplitude": perturb,
            "real_space_W2_four_levels": np.round(at_gate, 12).tolist(),
            "same_width_unperturbed_zero_count": int(sum(abs(at_zero) < 1e-12))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = Path(__file__).with_name("independent_results.json")
    result = main()
    if args.check:
        if result != json.loads(out.read_text(encoding="utf-8")):
            raise SystemExit("3149 independent results differ")
        print("3149 independent OK")
    else:
        out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
