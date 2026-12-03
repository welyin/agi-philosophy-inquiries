"""Material marker and equal-charge orientation calibration for a compact Dirac flavor source."""

import argparse
import hashlib
import json
import math
import runpy
from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SETUP = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
X = np.array([[0., 1.], [1., 0.]])
J = np.array([[0., 1.], [-1., 0.]])


def read(name):
    return json.loads((ROOT / SETUP[name]).read_text(encoding="utf-8"))


def marker(sign, material_sign, coupling_sign, angle):
    # Coordinate imaginary unit is used to compute the two separately labeled real blocks.
    u = math.cos(angle) * np.eye(2) - 1j * material_sign * coupling_sign * math.sin(angle) * X
    out = u @ (np.array([1, 1j * sign]) / math.sqrt(2))
    return float(abs(out[0]) ** 2 - abs(out[1]) ** 2)


def compact_source(order, old):
    a, p = 1 / 32, SETUP["reference_carrier_p"]
    rad, wr = old["gauss"](order, 0, a)
    u, wu = old["gauss"](order, -1, 1)
    radial_weights = 2 * math.pi * wr[:, None] * rad[:, None] ** 2 * wu
    g = old["bump"](rad, a)
    z = rad[:, None] * u
    norm = np.sum(radial_weights * g[:, None] ** 2)
    weights = radial_weights / norm
    gz = (-2 * rad / (a ** 2 * (1 - (rad / a) ** 2) ** 2) * g)[:, None] * u
    modes, momenta = [], []
    for s in (1, -1):
        phase = np.exp(1j * s * p * z)
        modes.append(phase * g[:, None])
        momenta.append(phase * (s * p * g[:, None] - 1j * gz))
    gram = np.array([[np.sum(weights * f.conj() * h) for h in modes] for f in modes])
    mom = np.array([[np.sum(weights * f.conj() * h) for h in momenta] for f in modes])
    np.testing.assert_allclose(mom, np.diag([p, -p]), atol=3e-10)
    np.testing.assert_allclose(gram.diagonal(), 1, atol=1e-12)
    overlap = gram[0, 1].real
    width = np.sum(weights * abs(momenta[0]) ** 2) - p ** 2
    # Explicit number-preserving, entirely real controlled single-occupation preparation.
    a0, a1 = math.sqrt((1 + overlap)/2), math.sqrt((1 - overlap)/2)
    for d in (-1, 1):
        gate = a0 * np.eye(4) + d * a1 * np.kron(X, J)
        np.testing.assert_allclose(gate.T @ gate, np.eye(4), atol=1e-12)
    return np.array([overlap, width, mom[0, 0].real, mom[1, 1].real])


def make_report():
    source = read("material_sources")
    wire, _ = runpy.run_path(str(ROOT / SETUP["material_code"]))["wire"]()
    np.testing.assert_allclose(wire[np.ix_([4, 2], [4, 2])], X)
    delta = source["delivered_line"]
    g = delta * read("material_contract")["coupling_over_gap"]
    old = runpy.run_path(str(ROOT / SETUP["flavor_code"]))
    stored_flavor = read("flavor_result")
    source_rows = [compact_source(order, old) for order in SETUP["calibration_grid"]]
    np.testing.assert_allclose(source_rows[0], source_rows[1], rtol=2e-8, atol=3e-10)
    h, var, plus, minus = source_rows[-1]
    ideal_pay = read("orientation_source")["return_probabilities_same_three_path_then_two_paths_at_tick_and_halftick"]
    assert ideal_pay["independent"][0] == 0.25
    angle = SETUP["quarter_window_angle"]
    half_angle = SETUP["additional_marker_holdout_angle"]
    archived = stored_flavor["finite_flavor_diagnostics"]
    tiny = Decimal(str(old["rational_certificate"]()["cycle_lower_float"]))
    with localcontext() as ctx:
        ctx.prec = 90
        cycles = []
        for time, expected in zip(SETUP["holdout_times"], archived, strict=True):
            raw = old["flavor_diagnostics"](old["continuum_moments"](64, time))
            val = Decimal(raw["C"])
            assert abs(val - Decimal(expected["C"])) < abs(val) * Decimal("1e-8")
            assert abs(val + Decimal(raw["conjugate_C"])) < abs(val) * Decimal("1e-50")
            assert val > tiny and abs(Decimal(raw["real_mixing_zero"])) < Decimal("1e-82")
            cycles.append(val)
        rows = []
        for mat, field, gs in product((1, -1), repeat=3):
            z = {s: marker(s, mat, gs, angle) for s in (-1, 1)}
            residual = sum(z[s] * (s * field) / 2 for s in (-1, 1))
            np.testing.assert_allclose(residual, mat * field * gs, atol=1e-14)
            hhalf = sum(marker(s, mat, gs, half_angle) * s * field / 2 for s in (-1, 1))
            np.testing.assert_allclose(hhalf, residual / math.sqrt(2), atol=1e-14)
            # A nonzero conditional common sea and apparatus momentum can depend on s.
            recoil = 0.
            for d, s in product((-1, 1), repeat=2):
                recoil += d * z[s] * (0.7 + 1.8 * s + (plus if d*s*field == 1 else minus)) / 4
            np.testing.assert_allclose(recoil, residual, atol=1e-12)
            rows.append({"bond_time_sign": mat, "field_sign": field, "g_sign": gs,
                         "recoil_statistic_over_hbar_p": round(recoil, 8),
                         "flavor_statistic_over_C": round(residual, 8),
                         "half_time_holdout_over_C": round(hhalf, 9)})
        mis = SETUP["nominal_sign_error_probability"]
        gain = 1 - 2 * mis
        # Hoeffding for score in [-6,6], target half of the worst certified signal.
        suff = 288 * math.log(2 / SETUP["false_declaration_probability"]) / (float(tiny) * gain) ** 2
        return {
            "middle_bond_g_KG": g, "quarter_time_in_hbar_per_KG": round(angle/g, 9),
            "opposite_wave_overlap": round(float(h), 12),
            "momentum_half_difference_in_hbar_per_length": round(float((plus-minus)/2), 10),
            "one_particle_momentum_variance_in_hbar_squared_per_length_squared": round(float(var), 7),
            "must_share_rank_two_source_plane": True,
            "finite_source_cycle_diagnostics": [format(float(c), ".8e") for c in cycles],
            "certified_cycle_lower_bound": format(float(tiny), ".10e"),
            "orientation_rows": rows, "marker_gain_for_registered_symmetric_misread": gain,
            "sufficient_worst_case_flavor_trials_at_registered_gain": format(suff, ".7e"),
            "independent_three_carrier_qualification_rate": ideal_pay["independent"][0],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = make_report()
    dest = ROOT / "results.json"
    if args.check:
        if report != json.loads(dest.read_text(encoding="utf-8")):
            raise SystemExit("Recomputed report differs from the registered report")
        print("1874 verified", hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:12])
    else:
        dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
