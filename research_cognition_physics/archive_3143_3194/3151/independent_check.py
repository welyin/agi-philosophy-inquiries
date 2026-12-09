"""Exact zero-mode energies for physical spatial twists and paired probes."""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path

OUT = Path(__file__).with_name("independent_results.json")
G = ((F(1), F(1, 3)), (F(1, 3), F(2)))
GI = ((F(18, 17), F(-3, 17)), (F(-3, 17), F(9, 17)))
B = ((0, F(1, 3)), (F(-1, 3), 0))


def mul(mat, vec):
    return tuple(sum(x * y for x, y in zip(row, vec)) for row in mat)


def dot(v, w):
    return sum(a * b for a, b in zip(v, w))


def weights(m, w):
    cov = tuple(x - y for x, y in zip(m, mul(B, w)))
    gw = mul(G, w)
    def square(sign):
        p = tuple(x + sign * y for x, y in zip(cov, gw))
        return dot(p, mul(GI, p)) / 4
    return square(1), square(-1)


def root(chirality, winding_sign):
    w = (winding_sign, 0)
    return tuple(a + chirality * b for a, b in zip(mul(B, w), mul(G, w))), w


def gap(chirality, winding_sign, twist, momentum_offset=F(0)):
    m, _ = root(chirality, winding_sign)
    m = (m[0], m[1] + momentum_offset)
    return sum(weights(m, (winding_sign, twist))) - sum(weights((0, momentum_offset), (0, twist)))


def report():
    cover_charges = {}
    for s in range(1, 13):
        m, _ = root(-1, 1)
        charge = s * m[1]
        cover_charges[s] = int(charge) % s if charge.denominator == 1 else None
    d = F(1, 8)
    pair = {}
    for chirality in [1, -1]:
        kind = "left" if chirality == 1 else "right"
        pair[kind] = {}
        for mode, db in [("common", d), ("opposite", -d)]:
            gaps = [gap(chirality, sign, d) + gap(chirality, -sign, db) for sign in [1, -1]]
            pair[kind][mode] = [str(x) for x in gaps]
    assert pair["right"]["common"] == ["2", "2"]
    assert pair["right"]["opposite"] == ["13/6", "11/6"]
    assert all(gap(sign, q, 0, d) == 1 for sign in [-1, 1] for q in [-1, 1])
    return {"round": 3151, "physical_spatial_twist_in_turns": str(d),
            "right_positive_winding_cover_deck_charge_mod_s": {str(k): v for k, v in cover_charges.items()},
            "untwisted_weights": {kind: [str(x) for x in weights(*root(c, 1))]
                                  for kind, c in [("left", 1), ("right", -1)]},
            "vacuum_energy_spatial_twist": str(sum(weights((0, 0), (0, d)))),
            "one_ring_gaps_after_subtracting_twisted_vacuum": {
                kind: [str(gap(c, q, d)) for q in [1, -1]]
                for kind, c in [("left", 1), ("right", -1)]},
            "pair_excitation_gaps_in_units_2pi_v_over_L": pair,
            "pure_momentum_offset_single_root_gaps": [str(gap(-1, q, 0, d)) for q in [1, -1]],
            "opposite_bias_pair_resonance_separation_in_cycles_per_time_v_over_L": "1/3",
            "Bell_return_probability_after_t_equals_3L_over_2v_ideal_common_opposite": [1, 0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = report()
    if args.check:
        assert json.loads(OUT.read_text(encoding="utf-8")) == output
        print("3151 independent check OK")
    else:
        OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

