"""Correlated matter preparations on the actual eleven-step receiver path."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASIS = tuple(product((0, 1), repeat=3))


def read_source(rel, expected):
    raw = (HERE.parent / rel).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected
    return json.loads(raw)


def atoms(delta):
    return {
        bits: F(1, 3) ** sum(bits) * F(2, 3) ** (3 - sum(bits))
        + (-1) ** (3 - sum(bits)) * delta
        for bits in BASIS
    }


def enumerate_family(delta, opportunity, cost):
    weights = atoms(delta)
    assert min(weights.values()) >= 0 and sum(weights.values()) == 1
    # All one- and two-piece diagonal joint probabilities, not just their means.
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for a, b in product((0, 1), repeat=2):
            actual = sum(p for bits, p in weights.items() if bits[i] == a and bits[j] == b)
            assert actual == F(2 ** (2 - a - b), 9)
    central = [sum(p * (sum(bits) - 1) ** k for bits, p in weights.items())
               for k in (1, 2, 3)]
    three_d = weights[1, 1, 1]
    three_p = weights[0, 0, 0]
    assert three_d + three_p == F(1, 3)
    assert central == [0, F(2, 3), 6 * three_d]
    predicted = 2 / central[2] - 1 if three_d else None
    assert predicted is None or predicted == three_p / three_d
    return {
        "delta": str(delta),
        "all_daughters": str(three_d),
        "all_parents": str(three_p),
        "geometry_centered_moments_in_units_c": [str(v) for v in central],
        "reverse_over_forward": str(predicted) if predicted is not None else "forward zero",
        "forward_per_registered_prepared_attempt": float(f"{float(opportunity*three_d):.11g}"),
        "reverse_per_registered_prepared_attempt": float(f"{float(opportunity*three_p):.11g}"),
        "geometry_third_moment_s^-6": float(f"{float(central[2])*cost**3:.11g}"),
    }


def audit():
    geo = read_source("2309/results.json", "015c4b67ff7229642d9e0293c8a346b6831472f32a0eb2607917e800ad6ce89c")
    path = read_source("2312/independent_results.json", "0f9f87899cd1ebb0122c4ab9f85e8e6cee47af8d8d817959221ab0b8e522844c")
    orig = read_source("../archive_2198_2240/2225/inputs.json", "54291300cb34d69240c47a859a0423af8058fba39bd45d94e76844aa51006513")
    ep = orig["matter_levels"]["B_parent"]
    ed = orig["matter_levels"]["B_daughter"]
    assert (ep, ed) == (15, 7)
    cap = 8 * 4 + 3 * ep
    def storage(daughters, high):
        return cap - (3-daughters)*ep - daughters*ed - high*4 - (8-high)

    levels = {storage(d, h) for d in range(4) for h in range(9)}
    battery = storage(3, 8)
    assert battery == storage(0, 0) == 24 and min(levels) == 0 and max(levels) == 48
    kpath = path["receiver_path_with_real_recorded_intermediate_splits"]
    d, h = 3, 8
    for k, nxt in zip(kpath, kpath[1:]):
        if nxt == k+3:
            h -= 1
        else:
            assert nxt == k-8
            d -= 1
        assert battery + nxt + (3-d)*ep + d*ed + 8 + 3*h == cap
    assert (d, h) == (0, 0)

    q = F(path["receiver_pair_gibbs_factor_per_cell"])
    p_empty = 1 / sum(q**n for n in range(orig["radiation_top"]+1))
    p_sequence = F(path["success_conditional_on_exact_initial_accounts_and_additional_controls"])
    opportunity = p_sequence * p_empty**2 / 256
    geometric = geo["geometry"]
    row = next(r for r in geometric["rows"] if r["b_over_d"] == 1)
    _, work, radiation = row["coefficients_M_W_R"]
    contrast = (ep-ed) * (work-radiation)
    size = contrast * geometric["tidal_unit_per_second_squared"]
    assert 1.70079 < contrast < 1.70080
    variants = [enumerate_family(x, opportunity, size)
                for x in (F(-1, 27), F(-1, 54), F(0), F(1, 54), F(2, 27))]
    assert [v["reverse_over_forward"] for v in variants] == ["forward zero", "17", "8", "5", "2"]
    return {
        "preparation_storage_range": [min(levels), max(levels)],
        "bank_charge_both_recorded_endpoints": battery,
        "total_energy_with_work2_and_empty_receivers": cap + 2,
        "c_dimensionless": round(contrast, 11),
        "c_s^-2": float(f"{size:.11g}"),
        "tag_delta_per_source": ep-ed,
        "population_scaling": "Fixed high or low rotor configuration and empty receivers before probe; entire admitted batch for the directional path.",
        "variants": variants,
        "measured_gravity_or_temperature": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    data = (json.dumps(audit(), indent=2, allow_nan=False) + "\n").encode()
    out = HERE / "independent_results.json"
    if cli.parse_args().check:
        if out.read_bytes() != data:
            raise SystemExit("2313 independent result mismatch")
    else:
        with out.open("xb") as stream:
            stream.write(data)
    print("2313 independent", hashlib.sha256(data).hexdigest()[:12])
