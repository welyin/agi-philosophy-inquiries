"""Compute the full physical pixel distributions for the two endpoint witnesses."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np

I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
H = np.array([[1, 1], [1, -1]]) / math.sqrt(2)


def screen(harmonic, bins):
    theta = 2 * math.pi * (np.arange(bins) + 0.5) / bins
    phase = 2 * harmonic * theta
    visibility = np.sinc(2 * harmonic / bins)
    effects = [(I + visibility*(math.cos(v)*X + math.sin(v)*Y)) / bins for v in phase]
    return phase, visibility, effects


def counts(rho, left, right):
    return np.array([[np.trace(rho @ np.kron(a, b)).real for b in right] for a in left])


def run():
    ax, vx, a = screen(1, 12)
    by, vy, b = screen(2, 16)
    v = float(vx*vy/4)
    score = np.cos(ax[:, None] + by)
    graph = np.array([1,1,1,-1]) / 2
    g = np.outer(graph, graph)
    rival = (np.eye(4) + np.kron(Y, Y)) / 4
    cg = counts(g, a, b)
    csep = counts(rival, a, b)
    assert np.max(np.abs(cg - csep)) < 1e-13
    analyzer = np.kron(I, H)
    bell = counts(analyzer @ g @ analyzer.T, a, b)
    plus = np.ones(4)/2
    fallback = counts(np.outer(plus, plus), a, b)
    assert abs(np.sum(bell * score)-2*v) < 1e-13
    assert abs(np.sum(fallback * score)-v) < 1e-13
    source = 6/35
    transmission = 0.98
    p = source * transmission**8
    total = p*bell + (1-p)*fallback
    assert abs(np.sum(total*score)-v*(1+p)) < 1e-13
    ell = 0.006
    offset = 0.003  # calibrated maximal score bias, apportioned symmetrically
    guaranteed_gap = v*p - 2*(ell + offset)
    shots = 1000000
    sampling = 0.004
    assert guaranteed_gap > 2*sampling
    # On pre-analyser accepted pairs the same loss-unbiased logic is much stronger.
    accepted_miss = 0.06
    accepted_margin = v - 2*accepted_miss
    return {k:round(float(z),11) for k,z in {
        "B":v, "bare_max_pixel_probability_difference":np.max(np.abs(cg-csep)),
        "rotated_graph_full_score":np.sum(bell*score), "separable_ceiling":v,
        "probability_all_source_and_eight_flights":p, "fallback_inclusive_score":np.sum(total*score),
        "max_miss_probability":ell,"other_score_bias":offset,
        "guaranteed_separation_before_sampling":guaranteed_gap,
        "separation_including_two_sampling_intervals":guaranteed_gap-2*sampling,
        "issued_pairs":shots, "sampling_halfwidth":sampling,
        "hoeffding_two_sided":2*math.exp(-shots*sampling**2/2),
        "accepted_pairs_gap_at_six_percent_miss":accepted_margin,
    }.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    data = run()
    out = Path(__file__).with_name("independent_results.json")
    if check:
        if json.loads(out.read_bytes()) != data:
            raise ValueError("Physical screen comparison differs")
    else:
        out.write_bytes((json.dumps(data, indent=2)+"\n").encode())
    print("2651 independent", hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12])
