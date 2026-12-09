"""Line-conditioned charge closure for the 2026 levitated silica experiment."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def value_range(line):
    return np.array([line["mode_e"]-line["lower_err"],line["mode_e"]+line["upper_err"]])


def ratios(cfg, beta_exits):
    low,high=cfg["low"],cfg["high"]
    c_low=cfg["alpha_primary_q_e"]
    c_high=c_low+(cfg["escaping_precursor_beta_q_e"] if beta_exits else 0)
    training=low["mode_e"]+c_low
    training_range=value_range(low)+c_low
    held=value_range(high)
    energy_ratio=high["alpha_MeV"]/low["alpha_MeV"]
    m=cfg["alpha_mass_MeV"]
    mom=lambda T:math.sqrt(T*(T+2*m))
    scales={f"energy_power_{p}":energy_ratio**p for p in cfg["powers"]}
    scales["momentum"]=mom(high["alpha_MeV"])/mom(low["alpha_MeV"])
    rows={}
    for name,factor in scales.items():
        pred=training*factor-c_high
        pr=training_range*factor-c_high
        rows[name]={"forecast_e":pred, "prediction_minus_published_e":pred-high["mode_e"],
                    "range_from_calibration_e":pr.tolist(),
                    "gap_to_holdout_rectangle_e":float(max(0.,pr[0]-held[1],held[0]-pr[1]))}
    ymin,ymax=(held[0]+c_high)/training_range[1],(held[1]+c_high)/training_range[0]
    return {"training_secondary_mode_e":training,"holdout_secondary_mode_e":high["mode_e"]+c_high,
        "admissible_scale_ratio":[ymin,ymax],"admissible_energy_exponent_rectangle":
        [math.log(ymin)/math.log(energy_ratio),math.log(ymax)/math.log(energy_ratio)],"models":rows}


def line_windows(cfg):
    lo,hi=cfg["low"],cfg["high"]
    line={}
    for a in (lo,hi):
        t,s=a["alpha_MeV"],cfg["published_label_window_sigma"]*a["sigma_MeV"]
        line[a["nucleus"]]=[t-s,t+s]
    leak={}
    for drift in [0.,.05]:
        gap_to_high=line[hi["nucleus"]][0]-lo["alpha_MeV"]*(1+drift)
        gap_to_low=hi["alpha_MeV"]*(1-drift)-line[lo["nucleus"]][1]
        cantelli=lambda sigma,gap:sigma**2/(sigma**2+gap**2)
        leak[str(drift)]={"Bi_to_Po_max":cantelli(lo["sigma_MeV"],gap_to_high),
                          "Po_to_Bi_max":cantelli(hi["sigma_MeV"],gap_to_low)}
    return {"acceptance_windows_MeV":line,"wrong_window_bound_per_parent_if_width_transfers":leak,
            "clean_gap_MeV":line[hi["nucleus"]][0]-line[lo["nucleus"]][1]}


def calculate(cfg):
    example_bi=np.array([0.,.2,.6,.2,0.,0.])
    po_copy=np.r_[0,example_bi[:-1]]
    po_other=np.array([0.,0.,.2,.6,0.,.2])
    def cdf_margin(candidate):
        F=np.cumsum(example_bi)
        shift=np.r_[0.,F[:-1]]
        G=np.cumsum(candidate)
        return float(max(0.,max(G-F),max(shift-G)))
    assert abs(sum(po_other)-1)<1e-12 and abs(sum(po_copy)-1)<1e-12
    return {"beta_exits":ratios(cfg,True),"beta_stops":ratios(cfg,False),
            "timing_halflives_per_fastest_ms_sigma":
            cfg["shortest_printed_timing_rms_ms"]*1000/cfg["po_halflife_us"],
            "energy_label_check":line_windows(cfg),
            "example_histogram":{"charge_levels":list(range(7,13)),
                "Bi":example_bi.tolist(),"Po_shifted":po_copy.tolist(),"Po_other":po_other.tolist(),
                "Po_modes_e":[7+int(np.argmax(p)) for p in (po_copy,po_other)],
                "CDF_obstruction_shifted":cdf_margin(po_copy),
                "CDF_obstruction_other":cdf_margin(po_other)}}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=1e-10,rtol=1e-10))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    r=calculate(cfg)
    path=HERE/"results.json"
    if args.check:
        assert close(r,json.loads(path.read_text(encoding="utf8")))
        print("3809 charge modes, transfer intervals and unknown-beta CDF constraints reproduced")
    else:
        path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
