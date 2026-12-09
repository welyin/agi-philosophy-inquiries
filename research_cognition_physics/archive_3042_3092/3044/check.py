"""3044. Transfer of a Zeeman spectrum to centre-of-mass observables."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def endpoints(reading):
    centre, width = reading
    return centre - width, centre + width


def breit_rabi_parameters(inputs):
    spec = inputs["source_atomic_spectroscopy"]
    mu = inputs["constants"]["muB_over_h_Hz_per_G"]
    g_i = spec["gI"]
    g_j = -g_i / spec["minus_gI_over_gJ"]
    # At positive bias the stretched state's magnetic moment is constant.
    stretched = (g_j / 2 + 1.5 * g_i) * mu
    factor = (g_j - g_i) * mu
    splitting = spec["hfs_Hz"]

    def properties(field):
        x = factor * field / splitting
        root = math.sqrt(1 + x + x*x)
        gradient = g_i*mu + factor*(1 + 2*x)/(4*root)
        derivative = (3/8)*factor**2/(splitting*root**3)
        # Rationalized difference sqrt(1+2x+x²) - sqrt(1+x+x²).
        gap = g_i*mu*field + splitting*x/(2*(1+x+root))
        return gap, stretched-gradient, gradient/stretched, derivative/stretched

    return properties


def rf_shift(constants, f2, f1, L):
    return constants["mass_Rb87_kg"]/(2*constants["h_Js"]) * (
        (2*math.pi)**2*(f2*f2-f1*f1)*(L*1e-6)**2
    )


def compute():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    r, s, c = inputs["frequency_run"], inputs["position_run"], inputs["constants"]
    calc = breit_rabi_parameters(inputs)
    B = r["bias_G"]
    gap, slope, ratio, _ = calc(B)
    assert 0.5 < ratio < 0.501
    freq, clean, loaded = [r[k] for k in (
        "calibration_m2_Hz", "holdout_m1_isolated_Hz", "holdout_m1_two_clouds_Hz")]
    f_lo, f_hi = endpoints(freq)
    f_linear = freq[0] / math.sqrt(2)
    scan = r["finite_field_stress_test"]
    bmin, bmax = scan["bias_range_G"]
    rise = scan["max_field_rise_G"]
    # r(B) increases and r'(B) decreases for B>=0. Bound r+2(B-B0)r'.
    low = math.sqrt(calc(bmin)[2]) * f_lo
    high = math.sqrt(calc(bmax+rise)[2] + 2*rise*calc(bmin)[3]) * f_hi
    measured_r = [(endpoints(clean)[0]/f_hi)**2, (endpoints(clean)[1]/f_lo)**2]
    loaded_gap = endpoints(loaded)[0]-high
    pos = s["calibration_m2_Hz"]
    sag = lambda f: c["reference_g_m_s2"]*1e6/(2*math.pi*f)**2
    pred_sag = [sag(f) for f in reversed(endpoints(pos))]
    amp = s["m1_inferred_intrap_amplitude_um"]
    tof_gain = math.hypot(1, (2*math.pi*pos[0]/math.sqrt(2))*s["free_flight_ms"]*1e-3)

    rf = inputs["prospective_three_point_RF"]
    extra = rf["max_nonquadratic_and_packet_error_Hz"] + 2*rf["max_probe_residual_per_position_Hz"]
    proposals = {}
    for label, data in [("isolated", clean), ("loaded_naive_transfer", loaded)]:
        corners = [rf_shift(c,*point) for point in itertools.product(
            endpoints(freq), endpoints(data), endpoints(rf["L_um"]))]
        proposals[label] = {
            "central_Hz": rf_shift(c, freq[0], data[0], rf["L_um"][0]),
            "reading_box_Hz": [min(corners)-extra, max(corners)+extra]}
    discriminant = proposals["isolated"]["reading_box_Hz"][0] - proposals["loaded_naive_transfer"]["reading_box_Hz"][1]
    assert low < clean[0] < high and loaded_gap > 6.7 and discriminant > 800
    assert pred_sag[0] < amp[0] < pred_sag[1]
    assert (endpoints(loaded)[0]-endpoints(clean)[1]) > 6.8

    return {
        "external_reference": {
            "gap_21_at_min_Hz": gap, "gap_slope_Hz_per_G": slope, "mu1_over_mu2": ratio,
            "f2_from_earlier_coil_coefficient_Hz_nominal_only":
            s["coil_frequency_coefficient_Hz_sqrt_T"]/math.sqrt(1e-4*B)},
        "isolated_frequency": {
            "linear_prediction_Hz": f_linear, "spectral_ratio_central_Hz": freq[0]*math.sqrt(ratio),
            "quadratic_field_conditional_box_Hz": [low, high],
            "r_mechanical_range": measured_r,
            "residual_clean_Hz_relative_to_linear": clean[0]-f_linear},
        "second_cloud": {
            "failure_min_gap_Hz": loaded_gap,
            "observed_shift_over_clean_central_percent": 100*(loaded[0]/clean[0]-1),
            "effective_extra_curvature_central_per_s2": (2*math.pi)**2*(loaded[0]**2-clean[0]**2)},
        "position_run_linear_model": {
            "central_um": sag(pos[0]), "box_um": pred_sag, "overlap_um": [
                max(pred_sag[0],endpoints(amp)[0]), min(pred_sag[1],endpoints(amp)[1])],
            "TOF_amplitude_gain_nominal": tof_gain},
        "prospective_RF": {"hypotheses": proposals, "minimum_gap_Hz": discriminant}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--check", action="store_true")
    choice.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = compute()
    path = HERE / "results.json"
    if args.write:
        with path.open("x", encoding="utf8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")
    elif data != json.loads(path.read_text(encoding="utf8")):
        raise SystemExit("3044 saved result mismatch")
    print("3044 Zeeman slopes, sag, mixture holdout and three-site RF check passed")
