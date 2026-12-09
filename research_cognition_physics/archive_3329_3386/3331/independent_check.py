"""Distinguishable-particle contrast from the original Table S1 and an imaging control."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
# central value, reported uncertainty in Kaufman et al., Table S1.
RAW={
    "2E":{"A1":(.722,.015),"A2":(.765,.016),"phase":(-.20,.07),
          "u":(.44,.04),"two_particle_fit":(.46,.02),"single_atom_baseline_fit":(.282,.012)},
    "2F":{"A1":(.77,.02),"A2":(.83,.02),"phase":(-.45,.07),
          "u":(.22,.02),"two_particle_fit":(.48,.02),"single_atom_baseline_fit":(.306,.018)}
}
X=np.array([[0.,1.],[1.,0.]])
Y=np.array([[0.,-1j],[1j,0.]])
Z=np.diag([1.,-1.])
ID=np.eye(2)
COINC=np.diag([0.,1.,1.,0.])


def contrast(a,b,phase,u,x1,x2):
    h=-np.kron(X,ID)-np.kron(ID,X)+u*(np.eye(4)-COINC)
    e,v=np.linalg.eigh(h)
    left=(ID+x1*X+a*(math.cos(phase)*Z-math.sin(phase)*Y))/2
    right=(ID+x2*X-b*(math.cos(phase)*Z-math.sin(phase)*Y))/2
    state=np.kron(left,right)
    assert min(np.linalg.eigvalsh(state))>-2e-14
    def value(t):
        evol=(v*np.exp(-1j*e*t))@v.T
        return float(np.trace(COINC@evol@state@evol.conj().T).real)
    omega=math.sqrt(16+u*u)
    p=[value(j*math.pi/(2*omega)) for j in range(4)]
    ampl=math.hypot(p[0]-p[2],p[1]-p[3])
    # Direct check of time dependence outside the four quadrature samples.
    for ang in (.79,2.7,5.95):
        recon=(p[0]+p[2])/2+(p[0]-p[2])*math.cos(ang)/2+(p[1]-p[3])*math.sin(ang)/2
        assert abs(recon-value(ang/omega))<2e-14
    Q=a*b
    formula=2*math.hypot(u*(x1+x2)-4*Q*math.cos(2*phase),
                          math.sqrt(16+u*u)*Q*math.sin(2*phase))/(16+u*u)
    assert abs(formula-ampl)<2e-14
    return ampl


def cohort(row):
    a,b,phase,u=[row[k][0] for k in ("A1","A2","phase","u")]
    corners=[]
    for l,r in itertools.product((-1,1),repeat=2):
        corners.append(contrast(a,b,phase,u,l*math.sqrt(1-a*a),r*math.sqrt(1-b*b)))
    boxes=[]
    for width in (1,2):
        al,ah=a-width*row["A1"][1],a+width*row["A1"][1]
        bl,bh=b-width*row["A2"][1],b+width*row["A2"][1]
        uh=u+width*row["u"][1]
        upper=ah*bh/2+uh*(math.sqrt(1-al*al)+math.sqrt(1-bl*bl))/8
        lower=row["two_particle_fit"][0]-width*row["two_particle_fit"][1]
        assert lower>upper
        boxes.append({"quoted_widths":width,"phase_independent_upper":upper,
                      "two_particle_fit_lower":lower,"remaining_margin":lower-upper})
    return {"published":row,"central_max_with_arbitrary_hidden_x":max(corners),
            "central_if_no_hidden_x":contrast(a,b,phase,u,0.,0.),
            "no_interaction_from_two_single_traces":a*b/2,"deterministic_boxes":boxes}


def run():
    image_spec={"merged_pair":(.26,.02),"HOM_dip":(.29,.04),"HOM_peak":(.22,.05)}
    common_low=max(a-b for a,b in image_spec.values())
    common_high=min(a+b for a,b in image_spec.values())
    return {"source":"https://arxiv.org/pdf/1312.7182","cohorts":{k:cohort(v) for k,v in RAW.items()},
            "imaging_two_to_one":image_spec,"common_single_width_interval":[common_low,common_high],
            "covariance_free_one_sd_upper_for_dip_minus_peak":.04+.05,
            "interpretation":"Universal deterministic envelopes under the two-mode factorized-input model, not confidence levels."}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=2e-9,abs_tol=2e-13)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    output=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert same(result,json.loads(output.read_bytes()))
        print("3331 interacting distinguishable-particle bounds and imaging controls verified")
    else:
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
