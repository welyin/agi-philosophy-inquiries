"""Independent readout split, thermometer bounds and cold-source transfer."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def block_summary(data):
    a, s = data.T
    assert (s > 0).all() and np.isfinite(data).all()
    w = 1 / s**2
    mean = w @ a / sum(w)
    chi_red = w @ (a-mean)**2 / (len(a)-1)
    return {"count": len(a), "mean":mean, "weight_sum":sum(w),
            "formal_width":1/math.sqrt(sum(w)), "reduced_chisq":chi_red,
            "overdispersion_width":math.sqrt(chi_red/sum(w))}


def thermal(temp0, delta, c):
    # Difference of fourth powers in a form stable around equal temperatures.
    t = temp0+delta
    return -c*delta*(t+temp0)*(t*t+temp0*temp0)


def temperature_needed(t0,a,c):
    return (t0**4 - a/c)**0.25 - t0


def calculate(p):
    raw = HERE/p["data_file"]
    assert hashlib.md5(raw.read_bytes()).hexdigest()==p["data_md5"]
    data = np.loadtxt(raw,delimiter=",",skiprows=1)
    half = len(data)//2
    all_rows, early, late = [block_summary(d) for d in (data,data[:half],data[half:])]
    assert len(data)==len(np.unique(data,axis=0))
    weights = data[:,1]**-2
    loo = (weights@data[:,0]-weights*data[:,0])/(sum(weights)-weights)
    cs = read(HERE/p["panda_previous"])["cesium"]
    reference, dref = cs["source_field_nm_s2"]
    published, dpub = cs["measured_nm_s2"], cs["combined_error_nm_s2"]
    c, dc = p["thermal_coefficient_magnitude_nm_s2_K4"]
    t0 = p["ambient_nominal_K"]
    d, dd = p["mass_minus_ambient_K"]
    therm = {}
    for n in (1,2):
        corners = [thermal(t0,x,y) for x,y in itertools.product(
            [d-n*dd,d+n*dd], [c-n*dc,c+n*dc])]
        therm[str(n)] = [min(corners),max(corners)]
    lo_all = published-2*dpub
    assert therm["2"][1] < lo_all
    gain = published/reference
    dgain = math.hypot(dpub, gain*dref)/reference
    obs, stat, syst = p["jaffe_net_measured_nm_s2"]
    transfers = {}
    for label in ("corrected","old"):
        geom, dgeom = p[f"jaffe_{label}_prediction_nm_s2"]
        pred = gain*geom
        dpred = math.hypot(dgain*geom, gain*dgeom)
        transfers[label] = {"pred":pred,"pred_width_independent_inputs":dpred,
                            "observed_minus_prediction":obs-pred,
                            "residual_over_formal_width":
                                (obs-pred)/math.hypot(dpred,stat,syst)}
    # Countermodel only constrains the weighted mean of the temperature, not each block.
    two_deltas = [temperature_needed(t0,part["mean"]-all_rows["mean"],c)
                  for part in (early,late)]
    tempbar = sum(row["weight_sum"]*td for row,td in zip([early,late],two_deltas))/all_rows["weight_sum"]
    return {"all_blocks":all_rows,"first":early,"second":late,
            "first_minus_second":early["mean"]-late["mean"],
            "split_difference_over_formal_width":(early["mean"]-late["mean"])
              /math.hypot(early["formal_width"],late["formal_width"]),
            "mean_if_one_unidentified_row_omitted_range":[min(loo),max(loo)],
            "thermal_only_windows":therm,
            "positive_published_lower_two_widths":lo_all,
            "relative_K_needed_for_full_signal_at_nominal_C":temperature_needed(t0,published,c),
            "relative_K_needed_for_lower_signal_at_two_width_high_C":temperature_needed(t0,lo_all,c+2*dc),
            "gain_using_published_value":gain,
            "gain_width_assuming_uncorrelated_marginals":dgain,
            "different_trajectory_transfers":transfers,
            "hypothetical_thermal_drift_K_by_half":two_deltas,
            "hypothetical_weighted_mean_drift_K":tempbar}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            verify(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-12,atol=1e-13)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate(read(HERE/"inputs.json"))
    if args.check:
        verify(result,read(HERE/"results.json"))
        print("3711 thermal envelope, archived blocks and corrected holdout checked")
    else:
        print(json.dumps(result,indent=2))
