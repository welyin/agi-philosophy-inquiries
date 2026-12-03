"""Blind scheduling, exact payment records and a dispersion-free two-band path test."""
import argparse
import hashlib
import importlib.util
import json
from fractions import Fraction as F
from math import acos, atan, pi, sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def num(x):
    return round(float(x),10)+0.


def records(cfg,old):
    exact=load("flux2099",HERE/cfg["exact_source_contacts"])
    start=tuple(cfg["initial_stops"])
    tags=cfg["packet_tags"]
    probs={}
    energy=F(str(old["stop_gap"]))
    source_gain=F(0)
    for tag in tags:
        for side in (1,-1):
            for (out,stop),prob in exact.collision((tag,start),side).items():
                mass=prob/(2*len(tags))
                label="".join(map(str,stop))
                probs[label]=probs.get(label,F(0))+mass
                packet_gain=energy*(int(out!=0)-int(tag!=0))
                stop_gain=energy*(sum(stop)-sum(start))
                assert packet_gain+stop_gain==0
                source_gain+=mass*stop_gain
    assert sum(probs.values())==1 and len(probs)==4 and min(probs.values())>0
    return {"rates":{key:{"exact":str(q),"value":num(q)} for key,q in sorted(probs.items())},
            "mean_stop_change_J":num(source_gain),"mean_circulating_packet_change_J":num(-source_gain)}


def transfer(x,gap,h):
    v=sqrt(x*(4-x))
    y=x+gap
    potential=h*h/sqrt(y*(y-4))
    a=potential/v
    phi=-atan(a)
    tau=(a/(1+a*a))*((y-2)/(y*(y-4))+(2-x)/(x*(4-x)))
    return 1/(1+1j*a),phi,tau,v


def run(cfg):
    old=json.loads((HERE/cfg["source"]).read_bytes())
    body=load("read2099",HERE/cfg["readout"])
    assert [old["stop_gap"],old["contact_exchange"],old["spacing"]]==[2.5,1,2]
    gap=old["stop_gap"]
    h=old["contact_exchange"]
    centers=cfg["frequency_centers"]
    half=cfg["tone_separation_halfwidth"]
    width=cfg["actual_tone_spectral_halfwidth"]
    tones=[float(round(x+q*half,10)) for x in centers for q in (-1,1)]
    dat=[]
    for x in tones+centers:
        t,phi,tau,v=transfer(x,gap,h)
        for support in [(0,0),(0,1),(1,0)]:
            modes,S=body.exact(x+gap*sum(support),h,gap,old["spacing"])
            i=modes.index((0,support))
            np.testing.assert_allclose(S[i,i],t if sum(support) else 1.,atol=2e-13)
        step=1e-5
        dv=(transfer(x+step,gap,h)[1]-transfer(x-step,gap,h)[1])/(2*step)
        assert abs(tau-dv)<2e-8
        dat.append({"x":x,"present_minus_empty_phase":num(phi),"wigner_hbar_per_J":num(tau),
                    "apparent_excess_length_sites":num(v*tau),"present_transmission":num(abs(t)**2)})
    momentum=[acos(1-x/2) for x in tones]
    assert abs((momentum[1]-momentum[0])-(momentum[3]-momentum[2]))<1e-14
    phases=[transfer(x,gap,h)[1] for x in tones]
    lo,hi=phases[1]-phases[0],phases[3]-phases[2]
    witness=lo-hi
    xlo,xhi=min(tones)-width,max(tones)+width
    vmin=min(sqrt(xlo*(4-xlo)),sqrt(xhi*(4-xhi)))
    atom_deriv=.5*(.5*(1/(xlo+gap)+1/(xlo+gap-4))+
                   max(abs(2-xlo),abs(2-xhi))/vmin**2)
    assert atom_deriv<1.8
    phase_error=8*cfg["phase_readout_error_per_amplitude_radian"]
    sample_error=4*width*atom_deriv
    geometry_error=4*width*(cfg["two_history_combined_residual_path_budget_sites"]/vmin+
                            cfg["two_history_combined_residual_clock_budget_hbar_per_J"])
    assert witness-sample_error-phase_error>geometry_error+phase_error
    return {"first_unrouted_packet":records(cfg,old),
            "tones_then_two_centers":dat,"low_then_high_phase_steps":list(map(num,[lo,hi])),
            "matched_two_band_phase_witness":num(witness),"phase_only_geometry_center_witness":0,
            "material_signal_interval_with_readout_error":[num(witness-phase_error-sample_error),
                                                          num(witness+phase_error+sample_error)],
            "geometry_absolute_witness_upper_with_readout_error":num(geometry_error+phase_error),
            "envelope_phase_slope_bound":num(atom_deriv)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(run(json.loads((HERE/"inputs.json").read_bytes())),indent=2)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        if target.read_bytes()!=raw:
            raise SystemExit("unrouted energy records or paired spectral observables differ")
    else:
        target.write_bytes(raw)
    print("2099 blind redistribution and matched-band phase",hashlib.sha256(raw).hexdigest()[:12])
