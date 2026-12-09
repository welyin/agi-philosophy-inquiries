"""Cross-readout check using printed spectroscopy, swap and sideband results."""
import argparse
import json
from math import exp, hypot, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def rectangular_swap(extra_markov_dephasing):
    rq = 1/CFG["qubit_energy_lifetime_ns_sd"][0]
    rm = 1/CFG["mechanical_energy_lifetime_ns_sd"][0]
    gamma = 1/CFG["qubit_ramsey_ns_sd"][0]+rm/2+extra_markov_dephasing
    g = pi * CFG["fig2b_gap_MHz"]/1000
    # State vector is P_qubit, P_mechanics, Im(rho_qubit,mechanics).
    gen = np.array([[-rq,0,-2*g], [0,-rm,2*g], [g,-g,-gamma]])
    lam, basis = np.linalg.eig(gen)
    weights = np.linalg.solve(basis, [1,0,0])
    def state(t):
        return (basis @ (weights * np.exp(lam*t))).real
    lo, hi = 0., 1000/(2*CFG["fig2b_gap_MHz"])
    for _ in range(52):
        mid = (lo+hi)/2
        if (gen @ state(mid))[1] > 0:
            lo = mid
        else:
            hi = mid
    best = (lo+hi)/2
    pops = state(best)
    assert 0 < pops[1] < 1 and 0 <= 1-sum(pops[:2]) < 1
    return {"max_mechanical_time_ns": best, "max_mechanical_fraction": pops[1],
            "fraction_at_reported_best_time": state(CFG["fig3b_best_swap_ns"])[1]}


def calculate():
    gap = CFG["fig2b_gap_MHz"]
    swap, ds = CFG["fig3b_inferred_swap_probability_sd"]
    per, dp = CFG["ed6_photon_probability_per_phonon_sd"]
    obs, err = CFG["text_photon_excess_sd"]
    ppi, dpi = CFG["fig4c_photon_with_pi_sd"]
    p0, d0 = CFG["fig4c_photon_without_pi_sd"]
    np.testing.assert_allclose(ppi-p0,obs)
    predicted = swap*per
    prediction_sd = sqrt((per*ds)**2 + (swap*dp)**2 + (ds*dp)**2)
    lifetime, dl = CFG["mechanical_energy_lifetime_ns_sd"]
    broadening = pi*CFG["mechanical_intrinsic_optical_FWHM_MHz"]/1000 - 1/(2*lifetime)
    bare = rectangular_swap(0.)
    linewidth = rectangular_swap(broadening)
    forecasts = {}
    for delay in CFG["holdout_stored_delay_ns_for_future_test"]:
        central = predicted*exp(-delay/lifetime)
        sd = central*hypot(prediction_sd/predicted, delay*dl/lifetime**2)
        forecasts[str(delay)] = {"photon_excess": central, "sd_approximate": sd}
    return {"gap_predicted_oscillation_MHz": gap, "time_domain_over_gap": CFG["fig3b_swap_oscillation_MHz_holdout"]/gap,
            "lossless_first_swap_ns": 1000/(2*gap), "minimum_mechanical_dephasing_model": bare,
            "linewidth_as_markov_dephasing_model": linewidth,
            "mechanical_ringdown_linewidth_MHz": 1000/(2*pi*lifetime),
            "assumed_extra_homogeneous_dephasing_per_ns": broadening,
            "sideband_and_swap_photon_excess": predicted, "photon_excess_sd_independent_calibrations": prediction_sd,
            "published_minus_predicted": obs-predicted, "residual_in_combined_sd": (obs-predicted)/hypot(err,prediction_sd),
            "sd_from_rounded_individual_count_errors": hypot(dpi,d0),
            "optical_minus_model_using_min_dephasing": obs-bare["max_mechanical_fraction"]*per,
            "equivalent_noise_quanta_in_qubit_reference_predicted": CFG["ed6_effective_noise_occupation_sd"][0]/swap,
            "equivalent_noise_quanta_in_qubit_reference_heldout": p0/obs,
            "proposed_extra_delay_after_swap": forecasts}


def clean(x):
    if isinstance(x, dict):
        return {k:clean(v) for k,v in x.items()}
    return float(f"{x:.10g}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=clean(calculate())
    target=HERE/"results.json"
    if parser.parse_args().check:
        assert data==json.loads(target.read_text(encoding="utf-8"))
        print("3288 printed spectroscopy, mechanical retention and optical holdout passed")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
