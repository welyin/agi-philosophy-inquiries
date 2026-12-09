"""Independent isospectral, odd-charge orbital shear. No lead result is an input."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def orbital_mixing():
    """Same-spin spinless local doublet; fermion ordering is 0,1."""
    ann = []
    for j in range(2):
        m = np.zeros((4, 4))
        for s in range(4):
            if s & (1 << j):
                sign = -1 if (s & ((1 << j) - 1)).bit_count() % 2 else 1
                m[s ^ (1 << j), s] = sign
        ann.append(m)
    n = sum(c.T @ c for c in ann)
    mixing = ann[0].T @ ann[1] + ann[1].T @ ann[0]
    assert np.allclose(n @ mixing, mixing @ n)
    assert np.allclose(mixing[[0, 3]], 0)
    return mixing[np.ix_([1, 2], [1, 2])]


def solve(p):
    h = p["h_J_s"]
    k = p["kB_J_K"]
    a = p["half_stroke_m"]
    f = p["nominal_mixing_force_aN"] * 1e-18
    xx = orbital_mixing()
    i2 = np.eye(2)
    x_a = np.kron(i2, np.kron(xx, i2))
    parity_pb = np.kron(xx, np.kron(i2, xx))
    ghz = np.zeros(8)
    ghz[[0, -1]] = 1 / math.sqrt(2)
    dephased = np.diag(ghz ** 2)
    rho = np.outer(ghz, ghz)
    charge_rows = {}
    for sign in (1, -1):
        trials = {}
        for at_O in (True, False):
            force = sign * int(at_O) * f * 1e18 * x_a
            got = {}
            for tag in (1, -1):
                project = (np.eye(8) + tag * parity_pb) / 2
                after = project @ rho @ project
                prob = np.trace(after)
                assert abs(prob - 0.5) < 1e-12
                got[str(tag)] = round(float(np.trace(force @ after) / prob), 10)
            assert abs(np.trace(force @ rho)) < 1e-12
            assert abs(np.trace(force @ parity_pb @ dephased)) < 1e-12
            trials["O" if at_O else "Oprime"] = got
        contrast = ((trials["O"]["1"] - trials["O"]["-1"]) -
                    (trials["Oprime"]["1"] - trials["Oprime"]["-1"])) / 2
        charge_rows[str(sign)] = {"per_group_added_force_aN": trials, "contrast_aN": contrast}

    thermal = {}
    for T in p["temperatures_K"]:
        beta = 1 / (k * T)
        free = {}
        end_force_aN = {}
        for x in (-a, 0.0, a):
            entries = []
            forces = []
            for signed_f in (f, -f):
                energy, u = np.linalg.eigh(-x * signed_f * xx)
                gibbs = np.exp(-beta * energy)
                entries.append(-k * T * math.log(float(gibbs.mean())))
                probs = gibbs / gibbs.sum()
                forces.append(float(np.dot(probs, np.diag(u.T @ xx @ u))) * signed_f)
            assert math.isclose(entries[0], entries[1], abs_tol=1e-38)
            assert math.isclose(forces[0], forces[1], abs_tol=1e-30)
            assert math.isclose(entries[0], -k * T * math.log(math.cosh(beta * f * x)), abs_tol=1e-37)
            free[str(x)] = entries[0]
            end_force_aN[str(x)] = forces[0] * 1e18
        thermal[str(T)] = {
            "absolute_anchor_move_correction_MHz_at_either_end": -free[str(a)] / h / 1e6,
            "symmetric_secant_added_force_aN": (free[str(-a)] - free[str(a)]) / (2 * a * 1e-18),
            "end_force_aN_both_sign_hamiltonians": end_force_aN,
        }

    cal = p["force_per_conditional_group_systematic_aN"]
    stat = p["allocated_additional_statistical_halfwidth_on_final_contrast_aN"]
    alpha = p["family_probability"]
    width = p["per_group_random_residual_hard_range_width_aN"]
    group_eps = stat / 2
    samples = math.ceil(width ** 2 * math.log(8 / alpha) / (2 * group_eps ** 2))
    signal = p["coefficient_design_range_aN"][0] * p["lower_abs_conditional_aligned_X_in_each_record_group"]
    return {
        "true_charge_isospectral_designs": charge_rows,
        "fully_thermalized_extra_free_energy_identical_for_both_designs": thermal,
        "unsigned_endpoint_spectrum_gap_MHz": 2 * f * a / (h * 1e6),
        "work_magnitude_over_full_stroke_for_pure_plus_X_MHz": 2 * f * a / (h * 1e6),
        "prepared_charge_dephased_original_partner_conditional_contrast_aN": 0,
        "conservative_signed_margin_after_systematics_aN": signal - 2 * cal,
        "conservative_signed_margin_after_statistics_aN": signal - 2 * cal - stat,
        "four_group_union_error_upper": 8 * math.exp(-2 * samples * group_eps ** 2 / width ** 2),
        "required_heralded_readouts_per_group": samples,
        "required_heralded_readouts_four_groups": 4 * samples,
        "minimum_traverse_speed_if_200ns_m_per_s": 2 * a / p["hold_s_reference_only"]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = solve(json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8")))
    dst = HERE / "independent_results.json"
    if args.check:
        assert json.loads(dst.read_text(encoding="utf-8")) == out
        print("3774 odd-charge equilibrium and partner-conditioned opposite-force audit passed")
    else:
        dst.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
