"""Exact-shell encoding of the topic-40 material into a collective thermal subsystem."""
import argparse
import hashlib
import json
from math import cos, floor, pi, sin, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def probabilities(weights):
    return [x / sum(weights) for x in weights]


def shell_weights(p):
    def weight(r):
        return p[r] if 0 <= r < len(p) else 0.0

    return [((weight(k) + weight(k - 2)) / 2, weight(k - 1))
            for k in range(len(p) + 2)]


def optima(p):
    ab = shell_weights(p)
    t = [min(a, b) for a, b in ab]
    original = min(min(a / b, 1.0) for a, b in ab if b > 0)
    return sum(t), original, t


def inner(x, y):
    return sum(a.conjugate() * b for a, b in zip(x, y))


def same(x, y):
    assert max((abs(a - b) for a, b in zip(x, y, strict=True)), default=0) < 1e-11


def vector(conditions):
    v = [0.] * 8
    for key, coefficient in conditions:
        v[int(key, 2)] = coefficient
    scale = sqrt(inner(v, v))
    return [value / scale for value in v]


def ladder_op(v, up):
    out = [0.] * 8
    for state, value in enumerate(v):
        for bit in (1, 2, 4):
            if bool(state & bit) != up:
                out[state ^ bit] += value
    return out


def swap(v, first, second):
    out = [0.] * len(v)
    for state, value in enumerate(v):
        mismatch = ((state >> first) ^ (state >> second)) & 1
        out[state ^ ((mismatch << first) | (mismatch << second))] = value
    return out


def check_encoding(p, t, source, low, delayed_pi=False):
    # Full register basis (three matter sites, ladder) for each orthogonal
    # reference label. Build the two nonzero success singular directions per shell.
    n = len(p)
    trunc = lambda x, k: [x[m] * sqrt(p[r]) if m.bit_count()+r == k else 0.
                          for m in range(8) for r in range(n)]
    full_source = [[x[m] * sqrt(p[r]) * ((-1)**r if delayed_pi else 1)
                    for m in range(8) for r in range(n)]
                   for x in source]
    output = [[0.] * (8*n) for _ in source]
    for k, (a, b) in enumerate(shell_weights(p)):
        input_vectors = [trunc(x, k) for x in source]
        same([inner(x, x) for x in input_vectors], [a, b])
        same([inner(*input_vectors)], [0])
        if not t[k]:
            continue
        assert t[k] <= min(a, b) + 1e-11
        for label, (vec, norm2) in enumerate(zip(input_vectors, (a, b))):
            dst = [low[label][m] if r == k-1 else 0.
                   for m in range(8) for r in range(n)]
            same([sum(abs(dst[m*n+r]) for m in range(8) for r in range(n)
                      if m.bit_count()+r != k)], [0])
            for ref, src in enumerate(full_source):
                coefficient = sqrt(t[k]) * inner(vec, src) / norm2
                for j, amplitude in enumerate(dst):
                    output[ref][j] += amplitude * coefficient
    for ref, out in enumerate(output):
        same(out, [low[ref][m] * sqrt(t[r+1]) *
                   ((-1)**(r+1+ref) if delayed_pi else 1)
                   for m in range(8) for r in range(n)])
    # Separate reference labels prove linearity on entangled inputs.
    return sum(inner(x, x) for x in output) / 2


def triplet_projection(v, k):
    shells = [i for i in range(8) if i.bit_count() == k]
    return abs(sum(v[i] for i in shells))**2 / len(shells)


def compute():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    source = [vector(zip(words, signs)) for words, signs in
              zip(cfg["source_occupation_strings_0_1"], cfg["source_relative_signs"])]
    low = [vector([("100", 1), ("010", -1)]),
           vector([("100", 1), ("010", 1), ("001", -2)])]
    high = [ladder_op(v, True) for v in low]
    for down, up in zip(low, high):
        same(ladder_op(up, False), down)
        same(ladder_op(down, False), [0.]*8)
        same(ladder_op(up, True), [0.]*8)
    for basis in (low, high):
        for i, x in enumerate(basis):
            same([-v for v in swap(x, 2, 1)], [(-1)**i * v for v in x])
            same([(a-b)/sqrt(3) for a, b in zip(swap(x, 1, 0), swap(x, 2, 0))],
                 basis[1-i])
    bare = [1 - sum(triplet_projection(v, k) for k in range(4)) for v in source]
    sweep = {}
    for n in cfg["sweep_levels"]:
        tent = probabilities([min(i, n+1-i) for i in range(1, n+1)])
        sine = probabilities([sin(pi*i/(n+1)) for i in range(1, n+1)])
        best, _, t = optima(tent)
        _, fixed, _ = optima(sine)
        same([best, fixed], [1 - 1/floor((n+1)**2/4), cos(pi/(n+1))])
        same([check_encoding(tent, t, source, low)], [best])
        same([check_encoding(sine, [0.]+[fixed*x for x in sine]+[0.], source, low)],
             [fixed])
        sweep[str(n)] = [best, fixed]
    p = probabilities(cfg["trial_population_weights"])
    assert len(p) == cfg["ladder_levels"]
    best, fixed, t = optima(p)
    same([check_encoding(p, t, source, low, delayed_pi=True)], [best])
    residual = probabilities(t[1:-1])
    q = cfg["heat_bit_excited_probability"]
    angle = pi*cfg["heat_pulse_g_times_tau_in_units_pi"]
    absorb = q * sin(angle)**2
    # Environmental phase flag or clean branch. In each subensemble the
    # material Choi ket has amplitudes (1, sign)/sqrt(2) in pairs of ref/logic.
    def held_out(weights):
        bell = sum(w * ((1+sign)/2)**2 for sign, w in weights)
        xx = sum(sign*w for sign, w in weights)
        return {"both_Bell_and_heat_per_birth": best*absorb*bell,
                "XX_times_unit_heat_per_birth": best*absorb*xx,
                "heat_per_birth": best*absorb, "encoded_Bell_conditional": bell}
    plus = [(1, 1.)]
    noisy = [(1, .5), (-1, .5)]
    return {
        "bare_half_spin_probability": bare, "best_consume_and_return_by_N": sweep,
        "tent_five": {"initial": p, "conditional_final": residual,
                      "initial_mean_energy": sum(i*v for i, v in enumerate(p)),
                      "final_mean_energy": sum(i*v for i, v in enumerate(residual)),
                      "success_change_allowed": best, "same_tent_success": fixed},
        "uniform_five_success": optima([.2]*5)[0],
        "thermal_exchange_probability_given_ready": absorb,
        "clean": held_out(plus), "hidden_phase_flag": held_out(noisy),
        "permutations_XZ_verified_both_energy_blocks": True,
        "half_period_ladder_delay_checked_against_original_encoder": True}


def rounded(item):
    if isinstance(item, dict):
        return {k: rounded(v) for k, v in item.items()}
    if isinstance(item, list):
        return [rounded(v) for v in item]
    return round(item, 10) if isinstance(item, float) else item


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(rounded(compute()), ensure_ascii=False,
                       indent=2, sort_keys=True) + "\n").encode()
    outfile = HERE / "results.json"
    if args.check:
        if outfile.read_bytes() != data:
            raise SystemExit("results differ")
    else:
        outfile.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
