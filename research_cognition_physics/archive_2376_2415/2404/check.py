"""Pion EMT and independent probe traces at fixed spacelike transfer."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ETA = np.diag([1., -1., -1., -1.])


def form_factors(q2, cfg, model):
    if model=="monopole":
        def term(key):
            alpha, pole = cfg[model][key]
            return alpha/(1+q2/pole**2)
    else:
        cut = 4*cfg["pion_GeV"]**2
        t0 = cut*(1-sqrt(1+cfg["z_tmax_abs_GeV2"]/cut))
        z = (sqrt(cut+q2)-sqrt(cut-t0))/(sqrt(cut+q2)+sqrt(cut-t0))
        def term(key):
            terms = cfg[model][key]
            return sum(c*z**j for j,c in enumerate(terms))
    return term("Aq")+term("Ag"),term("Dq")+term("Dg")


def entry(q2, cfg, model):
    t = -q2
    m = cfg["pion_GeV"]
    E2 = m*m+q2/4
    q = np.array([0,sqrt(q2),0,0])
    p = np.array([sqrt(E2),0,0,0])
    improvement = np.outer(q,q)-ETA*t
    a,d = form_factors(q2,cfg,model)
    source = 2*a*np.outer(p,p)+d*improvement/2
    def measured(probe):
        assert np.max(abs(q @ ETA @ probe))<1e-12
        return (np.sum(source*(ETA @ probe @ ETA))-np.trace(source @ ETA)*np.trace(probe @ ETA)/2)/probe[0,0]
    light = np.array([1,0,0,1])
    null_result = measured(np.outer(light,light))
    assert abs(null_result-2*E2*a)<1e-12
    slope = -.5+t*d/(8*E2*a)
    ratios = []
    mass = cfg["probe_mass_GeV"]
    for k in cfg["probe_transverse_momentum_GeV"]:
        K = np.array([sqrt(mass**2+k**2+q2/4),0,k,0])
        probe = 2*np.outer(K,K)-improvement/2
        theta = np.trace(probe @ ETA)/probe[0,0]
        assert abs(theta-(2*mass**2+t)/(2*(mass**2+k**2))) < 1e-12
        ratio = measured(probe)/null_result
        assert abs(ratio-1-theta*slope)<1e-12
        ratios.append((theta,ratio**2))
    first,second,third = ratios
    def h(row):
        theta,intensity=row
        return (intensity-1)/theta
    modsq=(h(second)-h(first))/(second[0]-first[0])
    re=(h(first)-first[0]*modsq)/2
    assert abs(re*re-modsq)<1e-11 and abs(re-slope)<1e-13
    forecast=1+2*third[0]*re+third[0]**2*modsq
    assert abs(forecast-third[1])<1e-12
    assert abs(8*E2*(re+.5)/t - d/a)<1e-12
    return {"A":round(a,8),"D":round(d,8),"D_over_A":round(d/a,8),
            "probe_trace_ratios":[round(r[0],8) for r in ratios],
            "normalized_cross_sections":[round(r[1],8) for r in ratios],
            "third_from_first_two":round(forecast,8)}


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    return {model:{str(q2):entry(q2,cfg,model) for q2 in cfg["spacelike_Q2_GeV2"]}
            for model in ("monopole","z_coeff")}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    blob=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if check or path.exists():
        assert path.read_bytes()==blob
    else:
        with path.open("xb") as fp:
            fp.write(blob)
    print("2404",hashlib.sha256(blob).hexdigest()[:12])
