"""Predict a two-station boundary from four-face, sector-resolved receipts."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent


def local_multiplicity(pairs, octet):
    # For (1+8)^2 the multiplicities of 1 and 8 are 2 and 4.
    return ((1, 0), (1, 1), (2, 4))[pairs][octet]


def count_receipts(ports, energies, shell):
    a_ports, b_ports = ports
    rows = Counter()
    for bits in product(range(2), repeat=a_ports+b_ports):
        a = sum(bits[:a_ports])
        b = sum(bits[a_ports:])
        for octet, copies in enumerate(({0: 1}, energies)):
            size = local_multiplicity(a, octet)*local_multiplicity(b, octet)
            for energy, count in copies.items():
                ways = count*size*shell(a+b+energy)
                if ways:
                    rows[octet, energy] += ways
    return rows


def solve():
    config = json.loads((HERE/"inputs.json").read_bytes())
    sites, total = config["reservoir_sites"], config["total_quanta"]

    def shell(taken):
        left = total-taken
        return comb(sites, left) if 0 <= left <= sites else 0

    neutral_six = shell(0)+3*shell(1)+4*shell(2)+2*shell(3)
    neutral_four = shell(0)+2*shell(1)+shell(2)
    results = {}
    for label, entries in config["flux_multiplicities"].items():
        copies = {int(energy): number for energy, number in entries.items()}
        small, large = (count_receipts(ports, copies, shell) for ports in config["ports_at_A_and_B"])
        flux = {energy: v for (octet, energy), v in small.items() if octet}
        extra = sum(flux.values())
        odds = Fraction(extra, neutral_four)
        shifted = sum(weight*Fraction(shell(3+m), shell(2+m)) for m, weight in flux.items())
        ratio = shifted/extra if extra else None
        predicted = neutral_six+2*extra+4*shifted
        assert predicted == sum(large.values()) and small[0, 0] == neutral_four
        p = Fraction(predicted, predicted+sum(small.values()))
        results[label] = {
            "four_sector_odds": str(odds), "four_sector_microstates": extra,
            "four_octet_mean_cost": str(Fraction(sum(m*v for m, v in flux.items()), extra)) if extra else None,
            "four_octet_mean_shell_ratio": str(ratio) if ratio is not None else None,
            "four_total": sum(small.values()), "six_total": int(predicted),
            "six_probability": str(p), "six_probability_decimal": round(float(p), 10),
        }
    a, b = (results[key] for key in ("spectrum_A", "spectrum_B"))
    for key in ("four_sector_odds", "four_octet_mean_cost", "four_total"):
        assert a[key] == b[key]
    assert a["six_total"]-b["six_total"] == 68
    assert results["one_zero_cost_octet"]["six_probability"] == "158/249"
    return {"vacuum_link_counts": [neutral_four, neutral_six], "models": results,
            "heldout_six_probability_difference": str(Fraction(a["six_probability"])-Fraction(b["six_probability"]))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    output = (json.dumps(solve(), indent=2)+"\n").encode()
    target = HERE/"results.json"
    if checking or target.exists():
        if target.read_bytes() != output:
            raise ValueError("Different conditional shape prediction")
    else:
        with target.open("xb") as file:
            file.write(output)
    print("2418 main", sha256(output).hexdigest()[:12])
