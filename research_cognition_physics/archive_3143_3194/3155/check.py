"""Newton-calibrated heterotic scale and a strong-coupling adjoint-threshold test."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TAU = 2*math.pi
SM = np.array([41/10,-19/6,-7.])
SUSY = np.array([33/5,1.,-3.])
ADJ = np.array([0.,2.,3.])
CONVERT = np.array([0.,2.,3.])/(12*math.pi)
PROJ = np.array([.5,-1.5,1.])
C = math.exp((1-.5772156649015329)/2)*3**(-.75)/(4*math.pi)
SM_B = np.array([[199/50,27/10,44/5],[9/10,35/6,12],[11/10,9/2,-26.]])
SUSY_B = np.array([[199/25,27/5,88/5],[9/5,25.,24.],[11/5,9.,14.]])


def gauge_only_shift(u, adj_log, y, x):
    # Integrate two-loop gauge polynomials on the one-loop orbit down from M.
    at_high = u*np.ones(3)
    delta = np.zeros(3)
    bands = [(SUSY+ADJ,SUSY_B+np.diag([0.,24.,54.]),adj_log),
             (SUSY,SUSY_B,y-adj_log),(SM,SM_B,x)]
    for j,(b,mat,width) in enumerate(bands):
        if j == 2:
            at_high = at_high+CONVERT
        low = at_high+b*width/TAU
        integral = np.array([width/a if bi==0 else TAU/bi*math.log1p(bi*width/(TAU*a))
                             for a,bi in zip(at_high,b)])
        delta += mat@integral/(8*math.pi**2)
        at_high=low
    # Electroweak and gravitational inputs stay fixed in the first-order refit.
    dy = delta[0]/(2*u-SUSY[0]/TAU)
    return delta, float(PROJ@delta + (PROJ@SUSY)*dy/TAU)


def solve(mz, ms, ew1, ew2, newton, mt, alpha5):
    a1,a2 = 4*math.pi/ew1**2,4*math.pi/ew2**2
    x=math.log(ms/mz)
    ls=C/math.sqrt(newton)
    # A=alpha_H^-1 > 4pi in the chosen weak branch.
    left,right=4*math.pi,60.
    def err(u):
        y=math.log(ls*math.sqrt(4*math.pi/u)/ms)
        return u+(SM[0]*x+SUSY[0]*y)/TAU-a1
    assert err(left)<0<err(right)
    for _ in range(60):
        u=(left+right)/2
        if err(u)>0:
            right=u
        else:
            left=u
    u=(left+right)/2
    mass=ls*math.sqrt(4*math.pi/u)
    y=math.log(mass/ms)
    base=u+(SM*x+SUSY*y)/TAU+CONVERT
    adj_log=TAU*(a2-base[1])/ADJ[1]
    required_triplet=mass*math.exp(-adj_log)
    predicted=base[2]+ADJ[2]*adj_log/TAU
    assert abs(predicted-(1.5*a2-.5*a1+((PROJ@SM)*x+(PROJ@SUSY)*y)/TAU)) < 1e-12
    decouple=math.log(mt/mz)/(3*math.pi)
    observed=1/alpha5+decouple
    residual=observed-predicted
    ratio=math.exp(-TAU*residual/ADJ[2])
    gauge_y=(TAU*(.5*a1-1.5*a2+observed)-(PROJ@SM)*x)/(PROJ@SUSY)
    gauge_mass=ms*math.exp(gauge_y)
    gauge_u=a1-(SM[0]*x+SUSY[0]*gauge_y)/TAU
    gauge_newton=C*C*(4*math.pi/gauge_u)/gauge_mass**2
    delta,shift=gauge_only_shift(u,adj_log,y,x)
    assert ms<required_triplet<mass and ms<required_triplet*ratio<mass
    return {"M_string_GeV":mass, "inverse_unified_alpha":u,
            "weak_triplet_GeV_from_electroweak":required_triplet,
            "equal_mass_predicted_alpha5":1/(predicted-decouple),
            "observed_minus_predicted_inverse":residual,
            "required_octet_over_triplet":ratio,
            "split_octet_GeV":ratio*required_triplet,
            "equal_mass_gauge_only_G_over_measured_G":gauge_newton/newton,
            "gauge_two_loop_shift_after_first_order_refit_inverse":shift,
            "gauge_two_loop_delta_by_port":delta.tolist()}


def run(c):
    keys=["g1_canonical_MSbar_six","g2_MSbar_six","G_N_GeV_minus_two",
          "top_matching_GeV","alpha_strong_5_held"]
    centers=np.array([c[k][0] for k in keys])
    widths=np.array([c[k][1] for k in keys])
    mz=c["MZ_GeV"]
    cases={}
    for ms in c["registered_effective_soft_scales_GeV"]:
        center=solve(mz,ms,*centers)
        vertices=[solve(mz,ms,*(centers+widths*np.array(signs)))
                  for signs in itertools.product((-1,1),repeat=5)]
        box={k:[min(v[k] for v in vertices),max(v[k] for v in vertices)]
             for k in ["M_string_GeV","equal_mass_predicted_alpha5","required_octet_over_triplet",
                       "observed_minus_predicted_inverse"]}
        cases[str(ms)]={"central":center,"input_rectangle":box}
    assert np.isclose(PROJ@SM,-.2) and np.isclose(PROJ@SUSY,-1.2)
    assert np.isclose(PROJ@CONVERT,0) and np.isclose(PROJ@ADJ,0)
    return {"string_scale_factor_GeV":C/math.sqrt(centers[2]),"cases_by_soft_GeV":cases}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(value) for k,value in v.items()}
    if isinstance(v,list):
        return [rounded(value) for value in v]
    return float(f"{v:.11g}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=rounded(run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    out=HERE/"results.json"
    if args.check:
        if result!=json.loads(out.read_text(encoding="utf-8")):
            raise SystemExit("3155 results differ")
        print("3155 OK")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
