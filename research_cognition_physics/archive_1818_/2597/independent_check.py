"""Separate the published two-isotope chirp data and a proposed two-frequency mirror test."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
ISOTOPES = ("87Rb", "85Rb")
T = (.020, .047)
OUTER = (1.3e-6, 3.2e-6)
MIDDLE = 8e-6
F = (1/T[1], 1/T[0])


def rounded_matrix(matrix):
    return [[round(v, 12) for v in row] for row in matrix]


def run():
    # Units: output phase divided by measured k_eff times mechanical displacement.
    ideal = [[4*math.sin(math.pi*f*t)**2 for f in F] for t in T]
    for i, t in enumerate(T):
        for j, f in enumerate(F):
            response = sum(w*cmath.exp(2j*math.pi*f*c) for c,w in ((-t,1),(0,-2),(t,1)))
            assert abs(response + ideal[i][j]) < 1e-12
    lip = [[2*math.pi*f*(o+MIDDLE) for f in F] for o in OUTER]
    phase_locked = [[(2*math.pi*f)**2*(o**2+MIDDLE**2)/4 for f in F] for o in OUTER]
    # Explicit endpoint perturbations test the universal bounds; proof is in independent_review.md.
    for i,t in enumerate(T):
        for j,f in enumerate(F):
            for mask in range(8):
                raw = 0j
                for k,(w,c,width) in enumerate(((1,-t,OUTER[i]),(-2,0,MIDDLE),(1,t,OUTER[i]))):
                    shift = (1 if mask & (1<<k) else -1) * width/2
                    raw += w*cmath.exp(2j*math.pi*f*(c+shift))
                assert abs(raw+ideal[i][j]) <= lip[i][j]+1e-12
                if i!=j:
                    assert abs(raw.real) <= phase_locked[i][j]+1e-12
    bright = [ideal[i][i]-lip[i][i] for i in range(2)]
    det_lower = bright[0]*bright[1]-lip[0][1]*lip[1][0]
    assert det_lower > 12
    actual_sig_ratio = 1.23e-7
    fit_sig_one_second = 5e-9 * math.sqrt(600)
    assert abs(fit_sig_one_second - actual_sig_ratio)/actual_sig_ratio < .005
    return {
        "scope":"Two rubidium isotopes, same reference mirror; 20/47-ms twin mechanical null has not been measured",
        "sources":{"unequal_windows":"https://arxiv.org/pdf/1710.06289",
                   "separate_shaker_experiment":"https://arxiv.org/pdf/1506.06535"},
        "published_unequal_window_inputs":{
            "rows":ISOTOPES,"T_ms":[20,47],"outer_pulse_us":[1.3,3.2],"middle_pulse_us":8,
            "cycle_rate_Hz":4,"reported_chirp_residual_sd_gain_20_47":2.6,
            "reported_chirp_residual_sd_gain_10_47":"approximately one",
            "chirp_scan_range_ratio_20_47":round((T[1]/T[0])**2,9),
            "chirp_scan_range_ratio_10_47":round((T[1]/.01)**2,9)},
        "mirror_holdout":{
            "frequencies_Hz":[round(f,12) for f in F],
            "absolute_ideal_phase_per_k_times_x":rounded_matrix(ideal),
            "complex_error_max_if_registered_pulses":rounded_matrix(lip),
            "cosine_null_abs_max_85_at_f1_87_at_f2":[round(phase_locked[1][0],12),round(phase_locked[0][1],12)],
            "both_columns_abs_det_lower_including_width":round(det_lower,12),
            "null_to_bright_complex_ratio_upper":[round(lip[1][0]/bright[0],12),round(lip[0][1]/bright[1],12)]},
        "separate_shaker_inputs_and_checks":{
            "drive_Hz":2.08,"ellipse_points":2000,"reported_dB_raw_approx":88,"reported_dB_with_inertial_correction":94,
            "amplitude_rejection_ratio_94_to_88":round(10**(6/20),9),
            "white_noise_extrapolated_600s_sigma_to_1s_in_g":float(f"{fit_sig_one_second:.8g}"),
            "reported_1s_in_g":actual_sig_ratio}
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    output=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=output:
            raise SystemExit("2597 independent mismatch")
    else:
        path.write_bytes(output)
    print("2597 independent PASS",hashlib.sha256(output).hexdigest()[:12])
