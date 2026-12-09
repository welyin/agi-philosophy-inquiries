"""Fixed-energy time-of-flight bounds independent of the unknown lattice orientation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "independent_inputs.json").read_bytes())


def minimum_hopping(E, M, beta, directions):
    continuum_beta_sq = 1 - (M / E)**2
    assert 0 < beta**2 < continuum_beta_sq
    return math.sqrt((E**2 - M**2) / (4 * directions * (1 - beta**2 / continuum_beta_sq)))


def speeds_on_shell(E, M, hopping, axes):
    w = (E**2 - M**2) / (4 * hopping**2)
    if w > axes:
        return None
    return math.sqrt((1 - (M/E)**2) * (1 - w/axes))


def solve():
    M, E = CFG["electron_rest_MeV"], CFG["energy_MeV"]
    energy_unit = M / CFG["registered_light_mass"]
    low = json.loads((HERE / CFG["previous_drift"]).read_bytes())
    electronics = []
    for j in CFG["registered_hoppings"]:
        hop = j * energy_unit
        row = {"J": j, "hopping_MeV": hop, "band_max_total_MeV": math.hypot(M, math.sqrt(12) * hop)}
        assert row["band_max_total_MeV"] < E
        row["constant_energy_drift_predictions_ns"] = []
        for beam in low["constant_energy_drifts"]:
            en = M + beam["energy_MeV"]
            times = [low["distance_m"] * 1e9 / low["speed_of_light_m_s"] /
                     speeds_on_shell(en, M, hop, n) for n in (1, 2, 3)]
            row["constant_energy_drift_predictions_ns"].append(times)
        electronics.append(row)
    required = []
    for optical in CFG["optical_vs_soft_relative_allowance"]:
        # v_e/v_soft=(v_e/v_visible)*(v_visible/v_soft)
        beta = (1 - CFG["optical_deficit_test"]) * (1 - optical)
        entry = {"optical_allowance": optical, "minimum_beta_vs_soft": beta}
        for n, label in ((3, "any_orientation"), (1, "axis")):
            hop = minimum_hopping(E, M, beta, n)
            entry[label] = {"hopping_MeV_lower": hop,
                            "pitch_fm_upper": CFG["hbar_c_MeV_fm"] / hop,
                            "unit_channels_if_architecture_retained": math.ceil(hop / energy_unit)}
            assert abs(speeds_on_shell(E, M, hop, n) - beta) < 2e-15
        required.append(entry)
    # Check both the fixed shell optimum and its direct group-velocity formula.
    rng = np.random.default_rng(3509)
    for j in CFG["registered_hoppings"]:
        k = rng.uniform(-math.pi, math.pi, (10000, 3))
        w = np.sin(k / 2)**2
        en = np.sqrt(M**2 + 4 * (energy_unit*j)**2 * w.sum(axis=1))
        v_sq = ((energy_unit*j) / en)**2 * (np.sin(k)**2).sum(axis=1)
        cap = (1 - (M/en)**2) * (1 - w.sum(axis=1)/3)
        assert np.all(v_sq <= cap + 3e-15)
        diag = np.linspace(.001, math.pi-.001, 1000)
        diag_e = np.sqrt(M**2 + 12 * (energy_unit*j)**2 * np.sin(diag / 2)**2)
        diag_v = np.sqrt(3) * energy_unit*j * np.sin(diag) / diag_e
        assert np.max(abs(diag_v**2 - (1 - (M/diag_e)**2)*np.cos(diag/2)**2)) < 1e-12
    return {"matched_matter_and_soft_speed": True, "small_hopping_candidates": electronics,
            "independent_11GeV_comparison": required}


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=3e-11, abs_tol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = solve()
    output = HERE / "independent_results.json"
    if args.check:
        assert same(result, json.loads(output.read_bytes()))
        print("3509 fixed-energy orientation bound, MeV traces and independent 11 GeV comparison verified")
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
