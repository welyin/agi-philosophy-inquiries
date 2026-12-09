"""Reproduce the two-protocol comparison on the Potts YIG sphere (stdlib)."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def slope_at_port(cal, port_hz, h, power_w):
    tau = 2 * math.pi
    coupling = tau * cal["photon_magnon_Hz"]
    omega = tau * cal["mechanical_MMIT_Hz"]
    split = math.sqrt(omega**2 - 4 * coupling**2)
    det_a = (omega + split) / 2
    det_m = (omega - split) / 2
    pump_hz = cal["cavity_Hz"] + det_a / tau

    def da(w):
        return tau * cal["cavity_FWHM_Hz"] / 2 - 1j * (det_a + w)

    def dm(w):
        return tau * cal["magnon_FWHM_Hz"] / 2 - 1j * (det_m + w)

    def xi(w):
        return 1 / (dm(w) + coupling**2 / da(w))

    incident_photons_per_s = power_w / (h * pump_hz)
    n_m = (coupling**2 * tau * port_hz * incident_photons_per_s
           / abs(da(0) * dm(0) + coupling**2)**2)
    magnetic_coupling = tau * cal["MMIT_coupling_mHz"] * 1e-3
    slope = (2 * magnetic_coupling**2 * n_m
             * (xi(-omega).real - xi(omega).real) / tau)
    return {"pump_GHz": pump_hz / 1e9, "bare_detuning_MHz": split / tau / 1e6,
            "magnons_per_mW": n_m, "slope_Hz_per_mW": slope}


def calculate(raw):
    cal, obs = raw["calibration"], raw["homodyne"]
    assert cal["cavity_internal_Hz"] + sum(cal["ports_Hz"]) == cal["cavity_FWHM_Hz"]
    rows = [slope_at_port(cal, p, raw["h_J_s"], raw["source_power_unit_W"])
            for p in cal["ports_Hz"]]
    widths = obs["same_fit_intercepts_Hz"]
    gases = obs["gas_order"]
    measured = obs["independent_slope_fits_mHz"]
    g0 = cal["MMIT_coupling_mHz"]
    p_low, p_high = obs["powers_below_above_mW"]
    thresholds = {}
    for gas, width in zip(gases, widths):
        thresholds[gas] = sorted(width / r["slope_Hz_per_mW"] for r in rows)
    ratios = {g: (gm/g0)**2 for g, gm in zip(gases, measured)}
    reference = gases.index("vacuum")
    relative = {}
    for gas, width, gm in zip(gases, widths, measured):
        relative[gas] = {
            "equal_g_ratio_to_vacuum": width/widths[reference],
            "gas_fit_implied_ratio_to_vacuum_at_equal_susceptibility":
                width/widths[reference] * (measured[reference]/gm)**2}
    fastest = max(r["slope_Hz_per_mW"] for r in rows)
    assert 0 < p_low < p_high < min(min(xs) for xs in thresholds.values())
    assert all(1 < f < 1.14 for f in ratios.values())
    return {
        "nominal_upper_magnon_blue_drive_by_port": rows,
        "coupling_squared_homodyne_over_MMIT": ratios,
        "air_homodyne_minus_MMIT_intercept_Hz": widths[0]-cal["MMIT_air_FWHM_Hz"],
        "conditional_blue_thresholds_mW_port_envelope": thresholds,
        "MMIT_air_only_threshold_mW": sorted(cal["MMIT_air_FWHM_Hz"]/r["slope_Hz_per_mW"] for r in rows),
        "observed_below_and_above_mW": [p_low, p_high],
        "lowest_required_slope_Hz_per_mW_if_one_of_listed_gases": min(widths)/p_high,
        "minimum_slope_multiplier_vs_fastest_nominal_port": min(widths)/p_high/fastest,
        "minimum_remaining_linewidth_at_0p68_Hz": min(widths)-fastest*p_high,
        "within_same_susceptibility_threshold_ratios": relative
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source", type=Path, help="extracted author TeX, exact v2 bytes")
    args = parser.parse_args()
    raw = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    if args.source:
        assert hashlib.sha256(args.source.read_bytes()).hexdigest() == raw["tex_sha256"]
    result = calculate(raw)
    output = HERE / "results.json"
    if args.check:
        assert json.loads(output.read_text(encoding="utf-8")) == result
        print("3903 checked")
    else:
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
