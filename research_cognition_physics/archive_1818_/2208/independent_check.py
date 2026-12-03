"""Two addressed sites in a finite XXZ tube. Times use J_ex / hbar."""
import argparse
import cmath
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path


def chain(sites):
    basis = list(combinations(range(sites), 2))
    index = {pair: j for j, pair in enumerate(basis)}
    source = (sites // 2 - 1, sites // 2)
    rows = []
    address_count = []
    for pair in basis:
        occupied = set(pair)
        neighbors = []
        for i in range(sites - 1):
            if (i in occupied) != (i + 1 in occupied):
                swapped = tuple(sorted(occupied ^ {i, i + 1}))
                neighbors.append(index[swapped])
        rows.append(neighbors)
        address_count.append(len(occupied.intersection(source)))
    return basis, rows, address_count, index[source]


def advance(rows, delta, state, t, order=36):
    # Subtract the uniform spin vacuum energy. Each domain wall costs Delta/2.
    term = state[:]
    ans = state[:]
    for n in range(1, order + 1):
        factor = -.5j * t / n
        term = [factor * (delta * len(js) * term[i] - sum(term[j] for j in js))
                for i, js in enumerate(rows)]
        ans = [a + b for a, b in zip(ans, term)]
    assert abs(sum(abs(a) ** 2 for a in ans) - 1) < 1e-10
    return ans


def experiment(sites, delta, t):
    basis, rows, marked, start = chain(sites)
    state = [0j] * len(basis)
    state[start] = 1
    half = advance(rows, delta, state, t)
    # H is real symmetric. Propagate back onto the same address, giving amplitude squared (no conjugation).
    sectors = [sum(a * a for a, k in zip(half, marked) if k == m) for m in range(3)]
    trials = {}
    for key, phi in (("free", 0), ("plus", math.pi/2), ("minus", -math.pi/2)):
        kicked = [a * cmath.exp(1j * phi * k) for a, k in zip(half, marked)]
        final = advance(rows, delta, kicked, t)
        ret = sum(a * cmath.exp(1j * phi * m) for m, a in enumerate(sectors))
        assert abs(final[start] - ret) < 1e-11
        trials[key] = abs(ret) ** 2
    trials["record_then_discard"] = sum(abs(a) ** 2 for a in sectors)
    return trials, half


def results():
    delta, rate, seconds = .986, 54., .02
    t = rate * seconds
    pos, hp = experiment(20, delta, t)
    neg, hn = experiment(20, -delta, t)
    sites = chain(20)[0]
    for sign, other in (("plus","minus"),("minus","plus"),("free","free"),
                        ("record_then_discard","record_then_discard")):
        assert abs(pos[sign] - neg[other]) < 1e-13
    assert max(abs(abs(a) - abs(b)) for a, b in zip(hp, hn)) < 1e-13
    assert max(abs(b - (-1)**(i+j+19) * a.conjugate()) for (i, j), a, b
               in zip(sites, hp, hn)) < 1e-13
    delta_p = pos["plus"] - pos["minus"]
    per_setting = .02 + 2*rate*(.0002 + .0002 + .0001) + 2*t*.01 + .01 + .01
    remaining = delta_p - 2*per_setting
    sample_size = math.ceil(-math.log(.05) / remaining**2)
    assert remaining > 0
    x = 4*t
    tail = x**37 / math.factorial(37) / (1-x/38)
    return {"schema": "2208.independent.v1", "delta_abs":delta, "rate_per_second":rate,
            "seconds_per_free_leg":seconds,"open_sites":20,"two_magnon_dimension":len(sites),
            "ferromagnetic_contact":pos,"reversed_longitudinal_contact":neg,
            "alternative_open_lengths":{str(n):experiment(n,delta,t)[0] for n in (14,26)},
            "ideal_contrast":delta_p, "per_leg_operator_taylor_tail_bound":tail,
            "per_setting_example_absolute_error":per_setting, "robust_contrast":remaining,
            "independent_preaccepted_shots_per_sign_for_5pct_wrong_sign":sample_size}


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, float):
        return float(format(obj, ".11g"))
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = json.dumps(rounded(results()), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if target.read_text(encoding="utf-8") != content:
            raise SystemExit("independent replay mismatch")
    else:
        target.write_text(content, encoding="utf-8")
    print("2208 independent", hashlib.sha256(content.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
