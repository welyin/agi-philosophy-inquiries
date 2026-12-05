"""Closed, finite charge inventories. Only the standard library is needed."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path


F = Fraction


def mean(values, probabilities):
    return sum(v * p for v, p in zip(values, probabilities, strict=True))


def normalize(counts):
    total = sum(counts)
    return [F(n, total) for n in counts]


def closed(weights, stock):
    # Count actual ordered pairs of sector microstates independently of reconstruction.
    states = [r for r, multiplicity in enumerate(weights) for _ in range(multiplicity)]
    counts = [0] * len(weights)
    for left in states:
        for right in states:
            if left + right == stock:
                counts[left] += 1
    return normalize(counts)


def recover(p_k, p_next):
    shape = [F(1)]
    for r in range(len(p_k) - 1):
        shape.append(shape[-1] * p_next[r + 1] / p_k[r])
    return shape


def mean_matched(shape, target):
    # Only the independently measured baseline mean fixes a tilt of the inferred shape.
    lo, hi = -24.0, 24.0
    for _ in range(95):
        mid = (lo + hi) / 2
        unnorm = [float(w) * math.exp(mid * r) for r, w in enumerate(shape)]
        if sum(r * v for r, v in enumerate(unnorm)) < target * sum(unnorm):
            lo = mid
        else:
            hi = mid
    return [v / sum(unnorm) for v in unnorm]


def example(w):
    k = len(w) - 1
    slots = range(k + 1)
    excess = [3 * math.comb(r, 2) for r in slots]
    p, biased = normalize(w), normalize([v * 2**r for r, v in enumerate(w)])
    r0, b0 = mean(slots, p), mean(excess, p)
    var = mean([(r - r0)**2 for r in slots], p)
    susceptibility = mean([(r - r0) * (b - b0) for r, b in zip(slots, excess)], p)
    p2, p3, p4 = [closed(w, i) for i in [2, 3, 4]]
    shape = recover(p3, p4)
    assert max(abs(a - b) for a, b in zip(p, mean_matched(shape, float(r0)))) < 1e-13
    u, v = p3[1] / p3[0], p4[2] / p4[1]
    assert p2[1] == u / (u + 2*v)
    for s in range(2*k + 1):
        inferred = normalize([shape[r]*shape[s-r] if 0 <= s-r <= k else 0 for r in slots])
        assert inferred == closed(w, s) == closed([x*2**r for r, x in enumerate(w)], s)
    tilted_r, tilted_b = mean(slots, biased), mean(excess, biased)
    return {
        "sector_weights": w, "closed_left_distributions_S3_S4_S2": [
            list(map(str, row)) for row in (p3, p4, p2)],
        "U_V_blind_center": list(map(str, (u, v, p2[1]))),
        "baseline_mean_R_var_R_excess_B_cov_BR": list(map(str, (r0, var, b0, susceptibility))),
        "biased_mean_R_excess_B": list(map(str, (tilted_r, tilted_b))),
        "on_work_off_recovered_net_work_in_units_Tln2": list(map(str, (k-r0, k-tilted_r, tilted_r-r0))),
    }


def calculate():
    # Per-particle table in units (6Y,3B,Le,Lmu,Ltau,R).
    q, le = (1,1,0,0,0,0), (-3,0,1,0,0,0)
    lmu, ltau = (-3,0,0,1,0,0), (-3,0,0,0,1,0)
    er, ur = (-6,0,1,0,0,1), (4,1,0,0,0,0)
    inverse = tuple(e + u - l - a for e, u, l, a in zip(er, ur, le, q))
    word = tuple(9*a + e + m + t for a, e, m, t in zip(q, le, lmu, ltau))
    assert inverse == (0,0,0,0,0,1) and word == (0,9,1,1,1,0)
    first, second = example([2,6,6,2]), example([4,3,12,1])
    assert first["baseline_mean_R_var_R_excess_B_cov_BR"][-1] == "9/4"
    assert second["baseline_mean_R_var_R_excess_B_cov_BR"][-1] == "63/40"
    eta = F(1, 20)
    assert abs(math.tanh(.5*math.log(float((1+eta)/(1-eta))))-float(eta)) < 1e-14
    return {
        "candidate_A": first, "candidate_B": second,
        "inverse_reaction_delta_6Y_3B_Le_Lmu_Ltau_R": inverse,
        "one_sphaleron_packet_same_units": word,
        "heldout_S2_center_when_extra_intercell_contact_doubles_center_weight_A": str(F(2*3, 2*3+2)),
        "uniform_relative_probability_error_example_and_absolute_prediction_error_cap": [str(eta), str(eta)],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n").encode()
    dest = Path(__file__).with_name("independent_results.json")
    if args.check:
        if dest.read_bytes() != raw:
            raise SystemExit("independent results differ")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
