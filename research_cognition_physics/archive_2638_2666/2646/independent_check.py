"""Compare one finite-band TM port and the tail of its available heat supply."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def in_band_modes(aspect, bottom, top):
    # Frequencies measured in pi*c/sqrt(A); bounds cover all positive m,n.
    ml = int(math.floor(top * math.sqrt(aspect)))
    nl = int(math.floor(top / math.sqrt(aspect)))
    return [(m, n) for m in range(1, ml + 1) for n in range(1, nl + 1)
            if bottom <= math.sqrt(m*m/aspect + n*n*aspect) <= top]


def tail_deficit(trials, q, quantum):
    # Target beta*quantum=log(2).  No incoming energy other than the positive events.
    cap_probability = {}
    for k in range(trials + 1):
        cap = math.floor(k / quantum)
        cap_probability[cap] = cap_probability.get(cap, Fraction(0)) + (
            math.comb(trials, k) * q ** k * (1 - q) ** (trials - k))
    assert sum(cap_probability.values()) == 1
    discrepancies = []
    for m in range(1, max(cap_probability) + 2):
        cap_tail = sum(prob for cap, prob in cap_probability.items() if cap >= m)
        discrepancies.append((Fraction(1, 2 ** m) - cap_tail, m))
    return max(discrepancies)


def run():
    lo, hi = 1.37, 1.53
    assert in_band_modes(1., lo, hi) == [(1, 1)]
    assert not in_band_modes(2., lo, hi)
    target_entropy = 2 * math.log(2)  # Geometric p_n=2^(-n-1), <n>=1.
    digits = 80
    direct = sum(-(2.**(-n-1)) * math.log(2.**(-n-1)) for n in range(digits))
    assert abs(target_entropy - direct) < 1e-15
    q = Fraction(6, 35)
    quantum = math.sqrt(2/5)
    rates = {}
    for trials in (1, 2, 4, 8):
        gap, event = tail_deficit(trials, q, quantum)
        rates[str(trials)] = {"threshold_n": event, "trace_distance_lower": str(gap)}
    assert rates["1"] == {"threshold_n": 1, "trace_distance_lower": "23/70"}
    return {"band_in_pi_c_over_root_area": [lo, hi], "square_modes": [[1, 1]],
            "aspect_two_modes": [], "nearest_frequency_margin": round(
                min(math.sqrt(2)-lo, hi-math.sqrt(2), math.sqrt(2.5)-hi), 9),
            "square_thermal_band_entropy": round(target_entropy, 10),
            "second_cavity_band_entropy": 0, "same_square_original_photon_energy_ratio": round(quantum, 10),
            "positive_input_only_repeated_trials": rates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = run()
    output = HERE / "independent_results.json"
    if args.check:
        assert data == json.loads(output.read_text(encoding="utf-8"))
    else:
        output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("2646 independent", hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12])
