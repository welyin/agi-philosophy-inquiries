"""One-dimensional charge update and Yang et al.'s correlated occupation readout."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def verify_tables(cfg, files):
    for path, digest in zip(files, cfg["table_sha256"]):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Dataverse tab file checksum mismatch")
    def read(path):
        with path.open(encoding="utf8", newline="") as handle:
            return list(csv.reader(handle, delimiter="\t"))
    assert [[float(x) for x in row] for row in read(files[0])[3:]] == cfg["rows_figure4_ms_lowA_sd_lowB_sd"]
    sample = [[float(x) for x in row[:3]] for row in read(files[1])[3:] if row[0] in ("3.6", "7.2", "10.9")]
    assert sample == cfg["rows_Ext9A0_ms_population_sd"]


def charge_stencil(link_bits):
    length = 2 * len(link_bits) + 1
    potential = [0] * length
    potential[1::2] = link_bits
    extended = [0, *potential, 0]
    laplacian = [2*extended[j+1] - extended[j] - extended[j+2] for j in range(length)]
    occupations = []
    for j in range(length):
        if j % 2:
            occupations.append(2*potential[j])
        else:
            occupations.append(1-extended[j]-extended[j+2])
    assert all(n >= 0 for n in occupations)
    assert laplacian == [n - int(j % 2 == 0) for j, n in enumerate(occupations)]
    assert sum(laplacian) == 0 and sum(j*n for j,n in enumerate(laplacian)) == 0
    return occupations


def run(tables):
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    if tables:
        verify_tables(cfg, tables)
    nlinks = cfg["design_matter_sites"] - 1
    legal = {v: charge_stencil(v) for v in itertools.product((0, 1), repeat=nlinks)
             if all(a*b == 0 for a, b in zip(v, v[1:]))}
    inserts = 0
    for v, state in legal.items():
        for k, bit in enumerate(v):
            other = v[:k] + (1,) + v[k+1:]
            if bit == 0 and other in legal:
                change = [b-a for a, b in zip(state, legal[other])]
                expected = [0] * len(state)
                expected[2*k:2*k+3] = [-1, 2, -1]
                assert change == expected
                inserts += 1
    joint = []
    for time, a, da, b, db in cfg["rows_figure4_ms_lowA_sd_lowB_sd"]:
        joint.append({"time_ms": time, "one_minus_summed_lower_estimators": 1-a-b,
                      "violation_upper_if_both_lower_edges_hold": min(1, 1 - max(0, a-da) - max(0, b-db)),
                      "link_sign_product_upper_from_central_B": 1-2*b,
                      "link_sign_product_upper_if_B_at_lower_edge": 1-2*max(0,b-db)})
    calibration = cfg["paper_calibration"]
    j = calibration["J_over_h_Hz"][0]
    u = calibration["U_over_h_Hz"][0]
    single, slow = 2*j, 4*j**2/u
    clock = []
    for t, pop, width in cfg["rows_Ext9A0_ms_population_sd"]:
        ideal = math.sin(math.pi * single * t * 1e-3)**2
        slow_pop = math.sin(math.pi * slow * t * 1e-3)**2
        clock.append({"time_ms": t, "single_ideal": ideal, "slow_unit_contrast": slow_pop,
                      "observed": pop, "quoted_width": width, "observed_minus_ideal": pop-ideal})
    assert joint[-1]["link_sign_product_upper_if_B_at_lower_edge"] < -0.35
    assert all(abs(row["observed_minus_ideal"]) < 0.04 for row in clock)
    return {"seven_matter_site_check_legal_configurations": len(legal), "raising_edges": inserts,
            "physical_atom_increment": [-1, 2, -1], "net_and_first_moment": [0, 0],
            "single_read_frequency_Hz": single, "wrong_slow_read_frequency_Hz": slow,
            "fast_period_ms": 1000/single, "first_odd_peak_ms": 500/single,
            "reading_calibration_test": clock, "correlated_triple_bounds": joint}


def match(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            match(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a,b):
            match(x, y)
    else:
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", nargs=2, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = run(args.tables)
    if args.check:
        match(output, json.loads((HERE / "results.json").read_text(encoding="utf8")))
        print("3064 checks passed")
    else:
        print(json.dumps(output, indent=2, allow_nan=False))
