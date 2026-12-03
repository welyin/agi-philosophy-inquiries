"""Dornes et al. text-only Fe pulse-echo check; nm/ps equals km/s."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def compute():
    fe = 15.5
    echo, echo_sd = 7.2,.1
    vl,vl_sd = 4.75,.10
    vt,vt_sd = 3.70,.20
    cap_v = np.array([9.088,6.422])
    cap = np.array([1.2,1.2])
    cap_xrr = np.array([2.3,2.7])
    tau_cap = 2*sum(cap/cap_v)
    pred_l = 2*fe/vl+tau_cap
    pred_t = 2*fe/vt  # Conservative: all extra travel times set to zero.
    sum_inv = sum(1/cap_v)
    inferred_cap = (echo-2*fe/vl)/sum_inv
    sigma = math.hypot(echo_sd,2*fe*vl_sd/vl**2)
    # Two zero-mean Gaussian oscillator occupations with the same projected
    # Debye-Waller second moment, common zero-point contribution removed.
    frequencies = np.array([1.,2.])
    occupancies = np.array([[1.,0.],[0.,2.]])
    variance = occupancies @ (1/frequencies)
    energy = occupancies @ frequencies
    assert np.allclose(variance,[1,1]) and np.allclose(energy,[1,4])
    round9 = lambda x: round(float(x),9)
    return {
        "paper":"https://doi.org/10.1038/s41586-018-0822-7",
        "published_optical_echo_ps":[echo,echo_sd],
        "xrd_v_odd_and_even_km_per_s":[[vt,vt_sd],[vl,vl_sd]],
        "intrinsic_fe_nm":fe,
        "assumed_cap_thicknesses_mgo_al_nm":cap.tolist(),
        "cap_roundtrip_ps":round9(tau_cap),
        "longitudinal_predicted_echo_ps":round9(pred_l),
        "observed_minus_predicted_ps":round9(echo-pred_l),
        "pred_diff_combined_sd_fixed_geometry_independent_ps":round9(sigma),
        "reflected_wave_v_min_by_positive_delays_km_s":round9(2*fe/echo),
        "odd_wave_min_crossing_time_ps_no_caps":round9(pred_t),
        "largest_Fe_thickness_for_odd_model_t_and_v_at_plus_two_widths_nm":
            round9((echo+2*echo_sd)*(vt+2*vt_sd)/2),
        "equal_mgo_al_holding_slowness_inferred_total_cap_nm":round9(inferred_cap),
        "the_same_width_for_fixed_geometry_and_independent_readouts_nm":round9(sigma/sum_inv),
        "predicted_echo_if_alternate_XRR_caps_ps":round9(2*fe/vl+2*sum(cap_xrr/cap_v)),
        "thermal_occupancy_pair_same_projected_variance":variance.tolist(),
        "corresponding_excess_slot_energies":energy.tolist(),
    }


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=(json.dumps(compute(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("stored result differs")
    else:
        with path.open("xb") as out:
            out.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
