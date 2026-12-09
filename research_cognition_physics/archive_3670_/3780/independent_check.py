"""Cross-predict the Hahn envelope from a stationary Gaussian phase process."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def envelope(t,tau,a):
    return math.exp(-(t/tau)**a)


def hahn_from_free(t,tau,a):
    return math.exp(-(2**(2-a)-1)*(t/tau)**a)


def box(pair):
    return [pair[0]-pair[1],pair[0]+pair[1]]


def extrema(v):
    return [min(v),max(v)]


def run(d):
    tf,sf=d["free_T_us"]
    a,sa=d["free_alpha"]
    te,se=d["echo_T_us"]
    b,sb=d["echo_alpha"]
    corners_f=list(itertools.product(box(d["free_T_us"]),box(d["free_alpha"])))
    corners_e=list(itertools.product(box(d["echo_T_us"]),box(d["echo_alpha"])))
    n=d["finite_increment_grid"]
    idx=np.arange(n)
    lag=np.abs(idx[:,None]-idx[None,:]).astype(float)
    cov=((lag+1)**a + np.abs(lag-1)**a - 2*lag**a)/n**a
    assert np.linalg.eigvalsh(cov).min()>0
    y=np.ones(n); y[n//2:]=-1
    assert abs(float(np.ones(n) @ cov @ np.ones(n))/2 - 1)<1.e-11
    assert abs(float(y@cov@y)/2 - (2**(2-a)-1))<1.e-11
    # Circular non-Gaussian pair, equal Ramsey and unequal Hahn. The quadrature
    # with 16 uniform phases integrates these first two harmonics exactly.
    angle=np.arange(16)*2*math.pi/16
    x=angle[:,None]; z=angle[None,:]
    alternatives=[]
    for bias in (-1,1):
        mass=(1+bias*np.cos(x-z))/16**2
        assert np.min(mass)>-1.e-15
        avg=lambda obs: 0.75+0.25*float(np.real(np.sum(mass*obs)))
        alternatives.append([avg(np.exp(1j*x)),avg(np.exp(1j*(x+z))),avg(np.exp(1j*(x-z)))])
    rows=[]
    for t in d["check_times_us"]:
        observed=envelope(t,te,b)
        pred=hahn_from_free(t,tf,a)
        assert abs(pred-envelope(t/2,tf,a)**4/envelope(t,tf,a))<1.e-12
        rows.append({"t_us":t,"pred_hahn":pred,"measured_fitted_hahn":observed,
          "pred_parameter_sensitivity":extrema([hahn_from_free(t,u,v) for u,v in corners_f]),
          "empirical_fit_parameter_sensitivity":extrema([envelope(t,u,v) for u,v in corners_e])})
    k_min=2**(2-(a+sa))-1
    k_max=2**(2-(a-sa))-1
    tau_range=[(tf-sf)/k_max**(1/(a+sa)),(tf+sf)/k_min**(1/(a-sa))]
    dt=d["shuttle_duration_us"]
    one=envelope(dt,tf,a)
    return {"gaussian_predicted_echo_T_us":tf/(2**(2-a)-1)**(1/a),
       "conservative_predicted_echo_T_us_box":tau_range,
       "echo_fit_T_us_box":box(d["echo_T_us"]),
       "predicted_vs_reported_echo_alpha":[a,b],
       "fit_checks":rows,"single_hop_envelope_loss":1-one,
       "nth_hop_envelopes":[[j,envelope(j*dt,tf,a),one**j] for j in d["shuttle_counts"]],
       "non_gaussian_half_full_echo_examples":alternatives}


def tidy(v):
    if isinstance(v,dict):return {k:tidy(x) for k,x in v.items()}
    if isinstance(v,list):return [tidy(x) for x in v]
    if isinstance(v,float):return float(format(v,".10g"))
    return v


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    cfg=ap.parse_args()
    result=tidy(run(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))))
    file=HERE/"independent_results.json"
    if cfg.check:
        assert result == json.loads(file.read_text(encoding="utf8"))
        print("3780 independent Gaussian/Hahn and shuttle-count limits checked")
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
