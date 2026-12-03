"""Gauge content and actual 2π response of one type of seven-leaf packet."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def color_multiplets(count):
    sectors = {(0, 0): 1}
    for _ in range(count):
        updated = Counter()
        for (a, b), m in sectors.items():
            for c, d in ((a + 1, b), (a - 1, b + 1), (a, b - 1)):
                if c >= 0 and d >= 0:
                    updated[c, d] += m
        sectors = updated
    assert sum(color_dimension(*irrep) * m for irrep, m in sectors.items()) == 3 ** count
    return sectors


def color_dimension(a, b):
    return (a + 1) * (b + 1) * (a + b + 2) // 2


def spin_half_copies(count):
    sectors = {0: 1}
    for _ in range(count):
        updated = Counter()
        for j2, m in sectors.items():
            updated[j2 + 1] += m
            if j2:
                updated[j2 - 1] += m
        sectors = updated
    assert sum((j2 + 1) * m for j2, m in sectors.items()) == 2 ** count
    return sectors


def report():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    records = {}
    for name, q, irrep, weak_j2, physical_j2 in cfg["targets"]:
        n = abs(q)
        # The color irreps in a power of the conjugate are dual to positive powers.
        color = tuple(irrep if q > 0 else reversed(irrep))
        cg = color_multiplets(n)[color] * spin_half_copies(n)[weak_j2]
        dim = color_dimension(*color) * (weak_j2 + 1)
        gauge_rate = Fraction(cg * dim, 6 ** n)
        assert cg > 0
        bare_sign = (-1) ** n
        spin_rate = {}
        for returned_leaves in range(n + 1):
            # Reuniting a packet with its named leaf gives a known singlet.
            unpaired = n - returned_leaves
            spins = spin_half_copies(unpaired)
            spin_rate[returned_leaves] = Fraction((physical_j2 + 1) * spins.get(physical_j2, 0),
                                                   2 ** unpaired)
        minimum = min(r for r in spin_rate if spin_rate[r] > 0)
        deterministic = min(r for r in spin_rate if spin_rate[r] == 1)
        assert minimum == ((n - physical_j2) % 2)
        assert deterministic == n - physical_j2
        records[name] = {
            "q": q, "number_of_charged_packets": n,
            "gauge_multiplicity": cg, "random_internal_gauge_acceptance": str(gauge_rate),
            "bare_rotation_sign": bare_sign, "required_rotation_sign": (-1) ** physical_j2,
            "minimum_reunited_leaves": minimum,
            "spin_probability_at_minimum": str(spin_rate[minimum]),
            "joint_probability_at_minimum": str(gauge_rate * spin_rate[minimum]),
            "reunited_for_certain_spin": deterministic,
            "all_spin_probabilities_by_reunited_count": {str(k): str(v) for k, v in spin_rate.items()},
        }
    # The kernel element tests both types of orbital angular momentum on arbitrary
    # finite words, including opposite charges and center-even neutral auxiliaries.
    for n_plus in range(13):
        for n_minus in range(13):
            n, q = n_plus + n_minus, n_plus - n_minus
            assert all((j2 - q) % 2 == 0 for j2 in spin_half_copies(n))
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    data = (json.dumps(report(), indent=2) + "\n").encode()
    out = HERE / "results.json"
    if cli.parse_args().check:
        assert out.read_bytes() == data
        print("2534 main", hashlib.sha256(data).hexdigest()[:12])
    else:
        out.write_bytes(data)
