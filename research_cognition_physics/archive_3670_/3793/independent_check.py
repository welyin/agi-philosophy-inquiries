"""Three calibrated probabilities bound the fourth; fixed-amplitude occupation holdouts."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent


def read(key):
    return json.loads((HERE/key).read_text(encoding="utf8"))


def build(cfg):
    src = importlib.util.spec_from_file_location("assumed_sheet",HERE/cfg["flux_builder"])
    model = importlib.util.module_from_spec(src)
    src.loader.exec_module(model)
    parent,old,pin,geo = [read(cfg[k]) for k in ("base","original","pin","static_geometry")]
    sh = model.Sample(parent["flux"],old,pin)
    _,_,bare = sh.matrices(*geo["fixed_twists_rad"])
    def n(k):
        x,y = geo[k]
        return sh.occ[:,x+sh.nx*y]
    a,b = n("A"),n("B")
    origin = bare + np.diag(sh.u*a)
    d = np.diag(parent["q0"]*(b-a))
    return origin-d,origin+d,b,parent["q0"],sh.v_hz,model.HK


def position_sweep(left,right,W,scale,duration,boltz,nu):
    h = np.block([[left,-(nu*1e6/(2*scale))*W.conj().T],[-(nu*1e6/(2*scale))*W,right]])
    e,vec = np.linalg.eigh(h)
    m = len(left)
    out = {}
    for t in duration:
        propagation = (vec[m:]*np.exp(-2j*np.pi*scale*1e-9*t*(e-e[0]))) @ vec[:m].conj().T
        out[t] = {T: np.linalg.norm(propagation@factor,'fro')**2 for T,factor in boltz.items()}
    return out


def interpolation(cal,nu,t):
    # Even interpolation polynomial: double zero at origin, simple points at +/- each dose.
    weights = [(nu/x)**2*math.prod((nu**2-y**2)/(x**2-y**2) for y in cal if y!=x) for x in cal]
    j = 2*len(cal)+2
    scal = np.pi*t/1000
    rem = 2**(j-1)/math.factorial(j)*(nu*scal)**2*math.prod(abs(nu**2-x**2)*scal**2 for x in cal)
    return np.array(weights),rem


def calculate(cfg):
    left,right,b,q,scale,h_k = build(cfg)
    el,ul = np.linalg.eigh(left)
    er,ur = np.linalg.eigh(right)
    boltz = {}
    for T in cfg["temperature_K"]:
        w = np.exp(-(el-el[0])*scale*h_k/T)
        boltz[T] = ul*np.sqrt(w/w.sum())
    cal = cfg["calibration_MHz"]
    targets = cfg["holdouts_MHz"]
    times = cfg["times_ns"]
    total = len(cfg["phase_slopes"])*len(times)*len(boltz)*len(cal)
    N = math.ceil(math.log(2*total/cfg["family_alpha"])/(2*cfg["binomial_mean_stat_goal"]**2))
    rev = ur[:,::-1]@ul.conj().T
    opp = position_sweep(left,right,rev,scale,times,boltz,targets[-1])
    out = {"number_fit_probabilities":total,"shots_each_training_probability":N,
           "total_preparations_for_calibration":N*total,"experiments":{}}
    for slope in cfg["phase_slopes"]:
        W = np.diag(np.exp(2j*q*slope*b))
        data = {nu:position_sweep(left,right,W,scale,times,boltz,nu) for nu in cal+targets}
        for t in times:
            amp_error = np.pi*t*cfg["tunnel_MHz_tolerance"]/1000
            tolerance = cfg["binomial_mean_stat_goal"]+cfg["each_probability_bias"]+amp_error
            for T in boltz:
                probs = np.array([data[nu][t][T] for nu in cal])
                for nu in targets:
                    w,R = interpolation(cal,nu,t)
                    pred = float(w@probs)
                    actual = data[nu][t][T]
                    rad = R+tolerance*abs(w).sum()+amp_error
                    lower,upper = max(0.,pred-rad),min(1.,pred+rad)
                    assert lower-1e-10<=actual<=upper+1e-10
                    assert abs(actual-pred)<=R+1e-9
                    rival = opp[t][T] if nu==targets[-1] else None
                    # Supplement: one calibration and one independent release, fixed local confidence.
                    shots = 1024
                    binary_error = math.sqrt(math.log(4/cfg["family_alpha"])/(2*shots))+cfg["each_probability_bias"]
                    travel = np.pi*t*(abs(nu-cal[-1])+2*cfg["tunnel_MHz_tolerance"])/1000
                    low_angle = max(0.,math.asin(math.sqrt(max(0.,probs[-1]-binary_error)))-travel)
                    high_angle = min(math.pi/2,math.asin(math.sqrt(min(1.,probs[-1]+binary_error)))+travel)
                    out["experiments"][f"{slope}_{T}_{t}_{nu}"]={
                        "calibration":probs.tolist(),"weights":w.tolist(),"center":pred,
                        "approximation_bound":R,"probability_interval":[lower,upper],
                        "model_holdout":actual,"changed_transport_holdout":rival,
                        "one_setting_interval_1024_trials_local_pair":[math.sin(low_angle)**2,math.sin(high_angle)**2],
                        "one_setting_each_reading_error":binary_error,
                        "changed_transport_excluded_after_holdout_margin":
                            None if rival is None else bool(rival+cfg["holdout_probability_halfwidth"]<lower)}
    return out


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if a is None:
        return b is None
    return math.isclose(a,b,abs_tol=2e-8,rel_tol=2e-6)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args = ap.parse_args()
    result = calculate(read("independent_inputs.json"))
    if args.check:
        assert close(result,read("independent_results.json"))
        print("3793 three-amplitude interpolation, uniform bounds and unitary high-control rival checked")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
