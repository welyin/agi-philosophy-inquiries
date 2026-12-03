"""Independent receiver calorimetry and edge-current ambiguities for Gubaydullin et al."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PRIMARY = "https://doi.org/10.1038/s41467-022-29078-x"
SOURCE = {
    "cold_K": [.168,.164], "bath_K":.127,"hot_inferred_K":.393,
    "cold_model_plot_K":[.176,.156], "volumes_cold_um3":[.036,.036],
    "volume_hot_um3":.048, "sigma_W_m3_K5":2e9,
    "flux_modulation_measured_approx_aW":[13.,10.],
    "flux_modulation_model_approx_aW":[.54,.54],
}


def rounded(items):
    return [round(float(x),9) for x in items]


def e_ph_aW(temp, volume):
    # um^3 -> m^3 and W -> aW cancel numerically.
    return SOURCE["sigma_W_m3_K5"]*volume*(temp**5-SOURCE["bath_K"]**5)


def channel_limit_aW(hot, cold):
    kb, h = 1.380649e-23, 6.62607015e-34
    return 1e18*math.pi**2*kb**2/(6*h)*(hot**2-cold**2)


def nodal(edges):
    hot_left, hot_right, left_right = edges
    return np.array([-(hot_left+hot_right),hot_left-left_right,hot_right+left_right])


def calculate():
    c, v = np.array(SOURCE["cold_K"]),np.array(SOURCE["volumes_cold_um3"])
    cold_loads = e_ph_aW(c,v)
    hot = SOURCE["hot_inferred_K"]
    bound = channel_limit_aW(c[0],c[1])
    model_bound = channel_limit_aW(*SOURCE["cold_model_plot_K"])
    m = np.array(SOURCE["flux_modulation_measured_approx_aW"])
    expected = np.array(SOURCE["flux_modulation_model_approx_aW"])
    signed_change = m*np.array([1.,-1.])
    temp_new = (SOURCE["bath_K"]**5+(cold_loads+signed_change)/(v*SOURCE["sigma_W_m3_K5"]))**.2
    # A fixed small background plus either family of passive radiative edges yields
    # the same temperatures. These are possible positive rates, not parameter fits.
    baseline = np.array([16.,15.,11.])
    left_right_changes = baseline+np.array([3.,0.,-10.])
    hot_split_changes = baseline+np.array([13.,-10.,0.])
    background = cold_loads-nodal(baseline)[1:]
    for edges in [left_right_changes,hot_split_changes]:
        np.testing.assert_allclose(nodal(edges)-nodal(baseline),[-3.,13.,-10.])
        limits = [channel_limit_aW(hot,temp_new[0]),channel_limit_aW(hot,temp_new[1]),
                  channel_limit_aW(temp_new[0],temp_new[1])]
        transmissions = edges/limits
        assert np.all((transmissions>0)&(transmissions<1))
        np.testing.assert_allclose(e_ph_aW(temp_new,v),background+nodal(edges)[1:],atol=3e-10)
    assert abs(model_bound/bound-5.) < 1e-11
    return {"paper":PRIMARY,"printed_inputs":SOURCE,
            "net_electron_phonon_load_fW":rounded(cold_loads/1e3),
            "hot_electron_phonon_power_if_inferred_Th_used_fW":round(e_ph_aW(hot,SOURCE["volume_hot_um3"])/1e3,9),
            "one_channel_bound_L_to_R_at_measured_temps_fW":round(bound/1e3,9),
            "one_channel_bound_L_to_R_at_model_temps_fW":round(model_bound/1e3,9),
            "minimum_non_LR_single_photon_channel_contribution_to_R_fW":round((cold_loads[1]-bound)/1e3,9),
            "minimum_non_LR_single_photon_channel_fraction_of_R":round(1-bound/cold_loads[1],9),
            "modulation_experiment_over_model":rounded(m/expected),
            "equivalent_exact_small_temperature_changes_uK_if_plus_L_minus_R":rounded((temp_new-c)*1e6),
            "counterexample_edge_order":["H_to_L","H_to_R","L_to_R"],
            "counterexample_edges_aW":{"baseline":rounded(baseline),"change_LR":rounded(left_right_changes),
                                       "change_hot_split":rounded(hot_split_changes)},
            "counterexample_background_fW":rounded(background/1e3),
            "counterexample_identical_net_change_H_L_R_aW":rounded(nodal(hot_split_changes)-nodal(baseline))}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    raw=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if raw!=path.read_bytes():
            raise SystemExit("2387 independent result mismatch")
    else:
        with path.open("xb") as out:
            out.write(raw)
    print("2387 independent PASS "+hashlib.sha256(raw).hexdigest()[:12])
