"""Re-evaluate the NIST-4 two-mode intervention without fitting the comparison."""
import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def loaded_voltage(emf, resistance, leakage):
    """Passive monotone branch. Solve the electrical equation at fixed velocity."""
    lo, hi = 0.0, abs(emf)
    for _ in range(80):
        mid = .5*(lo + hi)
        if mid + resistance*leakage(mid) > abs(emf):
            hi = mid
        else:
            lo = mid
    return math.copysign(.5*(lo + hi), emf)


def calc(cfg):
    rc = cfg["coil_ohm"]
    rp = cfg["added_shunt_megohm"]*1e6
    emf = cfg["velocity_mode_coil_voltage_V"]
    force_u = cfg["force_mode_coil_voltage_V"]
    v = cfg["vnom_mm_s"]*1e-3
    loss = rc/(rc+rp)
    keep = 1-loss
    def linear(u):
        return u/rp
    def threshold(u):
        return (u/rp)*(1 + max(abs(u)/force_u-1, 0)**2)
    # Supply sees both parallel currents; only coil current makes the static force.
    ic = force_u/rc
    assert math.isclose(ic/(ic+threshold(force_u)), keep, rel_tol=1e-14)
    nominal = loaded_voltage(emf, rc, linear)
    assert math.isclose(nominal/emf, keep, rel_tol=1e-14)
    assert nominal == loaded_voltage(emf, rc, threshold)
    leakage = linear(nominal)
    assert math.isclose(emf*leakage, (rc+rp)*leakage**2, rel_tol=1e-14)
    gamma = cfg["relative_Blfitted_slope_ppb_per_mm_s"]
    gamma_err = cfg["slope_uncertainty_ppb_per_mm_s"]
    speeds = []
    for factor in (.5,1,1.5,2):
        e = emf*factor
        passive = loaded_voltage(e,rc,threshold)
        linear_u = loaded_voltage(e,rc,linear)
        ratio = keep/(passive/e)
        speeds.append({"v_over_nominal":factor, "added_linear_terminal_V":linear_u,
                      "added_threshold_terminal_V":passive,
                      "threshold_ratio_relative_to_linear_ppb":(ratio-1)*1e9,
                      "published_baseline_velocity_fit_center_ppb":gamma*(factor-1)*v*1000,
                      "published_baseline_velocity_fit_one_standard_uncertainty_ppb":
                          gamma_err*abs(factor-1)*v*1000})
    return {
        "per_mode_loss_ppb":loss*1e9,
        "two_mode_shunt_over_no_shunt_relative_shift_ppb":0.,
        "force_only_branch_shift_ppb":-loss*1e9,
        "velocity_only_branch_shift_ppb":rc/rp*1e9,
        "one_sided_shift_over_published_resolution":loss*1e9/cfg["paper_shunt_comparison_uncertainty_ppb"],
        "nominal_motional_shunt_nW":nominal*leakage*1e9,
        "nominal_motional_coil_Joule_pW":rc*leakage**2*1e12,
        "nominal_additional_drag_uN_ideal":emf*leakage/v*1e6,
        "nominal_force_mode_shunt_nW":force_u**2/rp*1e9,
        "published_shunt_result":"consistent within reported relative uncertainty; centre not given",
        "speed_rows":speeds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    results = calc(cfg)
    target = ROOT/"results.json"
    if args.check:
        saved = json.loads(target.read_text(encoding="utf-8"))
        assert saved == results
        assert results["one_sided_shift_over_published_resolution"] > 37
        assert abs(results["speed_rows"][1]["threshold_ratio_relative_to_linear_ppb"]) < 1e-5
        assert results["speed_rows"][-1]["threshold_ratio_relative_to_linear_ppb"] > 1000
        print("same-coil intervention, work/heat budget, and reciprocal-model alternatives checked")
    else:
        if target.exists():
            raise FileExistsError(target)
        target.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
