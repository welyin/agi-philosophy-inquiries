from pathlib import Path
import argparse
import json
import math

import numpy as np


root = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_text(encoding="utf8"))
cfg = read(root / "inputs.json")


def verify():
    measured_ratio = cfg["tau_MeV"] / cfg["electron_MeV"]
    old_bound = cfg["old_charged_ratio_upper"]
    p = cfg["central_momentum_eV"]
    eta = cfg["relative_momentum_radius"]
    jitter = cfg["relative_time_window"]
    m0 = cfg["neutral_lightest_eV"]
    dm = np.array([0., cfg["neutral_delta21_eV2"], cfg["neutral_delta31_eV2"]])
    energy = np.sqrt(p*p + m0*m0 + dm)
    differences = dm/(energy + energy[0])
    t = np.pi / differences[2]
    s12, s23, s13 = np.sqrt(cfg["mixing_sin2"])
    c12, c23, c13 = np.sqrt(1 - np.array(cfg["mixing_sin2"]))
    cp = c12*c23*c13**2*s12*s23*s13*math.sin(math.pi*cfg["dirac_phase_in_pi"])
    x, y = differences[1:]*t/2
    gap = 16*abs(cp*math.sin(x)*math.sin(y)*math.sin(y-x))
    phase = math.pi*(eta+jitter)/(1-eta)
    rms_evinv = 6/(eta*p) + 10/p + t*(1+jitter)*eta/(1-eta)
    spatial_tail = rms_evinv * cfg["hbar_c_eVm"]/cfg["aperture_core_m"]
    # A known central transfer is reserved beforehand. Residual shifts cover the
    # entire momentum support and the flavor-dependent envelope of energy.
    per_shift = 6*(eta*p+max(differences))/cfg["reference_halfwidth_eV"]
    reference_distance = 4*per_shift
    # Per row: preparation swap (unitary norm), detector effect (operator norm),
    # and real source and collector reference mismatches (trace distance).
    cutoff_per_row = (math.pi+2)*2*spatial_tail
    loss = 4*phase+2*cutoff_per_row+4*reference_distance
    usable = gap-loss
    history = read(root / cfg["receiver_prior"])
    history_p = [row["population"] for row in history["rows"]]
    assert len(history_p)==2 and all(0 < v < .5 for v in history_p)
    assert history and gap > .02 and spatial_tail < .000006 and usable>0
    heat = [abs(1-2*v)*usable-2*cfg["per_probability_calibration_error"] for v in history_p]
    assert min(heat)>.008
    return dict(charged_ratio=measured_ratio,
                minimum_common_relative_matching_error=(measured_ratio-old_bound)/(measured_ratio+old_bound),
                minimum_symmetric_log_matching_error=.5*math.log(measured_ratio/old_bound),
                baseline_km=t*cfg["hbar_c_eVm"]/1000,
                central_time_reversal_gap=gap, phase_error_each=phase,
                spatial_tail_norm_each=spatial_tail, translated_reference_error_each=reference_distance,
                two_row_loss_before_thermal=loss, finite_flavor_gap_lower=usable,
                thermal_contrast_lower_after_two_calibrations=heat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = verify()
    path = root / "results.json"
    if args.check:
        expected = read(path)
        for key,value in result.items():
            np.testing.assert_allclose(value, expected[key], rtol=2e-12, atol=2e-14)
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("2822: common pole-mass obstruction and finite hierarchical packet contrast")
