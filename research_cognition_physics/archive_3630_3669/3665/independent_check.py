"""Free interior shape on the constrained finite-area slab; no SciPy."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def propagate(half, initial, zeta, steps):
    def jet(x):
        a,s,h,az,sz,hz=x
        arc2=sz*sz+math.exp(2*s)*hz*hz
        return np.array([az,sz,hz,az*az/(4*a)-zeta*a*arc2,
                         math.exp(2*s)*hz*hz-az*sz/a,-(2*sz+az/a)*hz])
    dz=half/steps
    x=initial.copy()
    for _ in range(steps):
        k1=jet(x)
        k2=jet(x+dz*k1/2)
        k3=jet(x+dz*k2/2)
        k4=jet(x+dz*k3)
        x+=dz*(k1+2*k2+2*k3+k4)/6
    return x


def compute():
    half=CFG["half_slab"]
    # Registered endpoint protocol has H=2Z and flat, fully held h'=1.
    H=2*half
    zeta=CFG["base_beta"]
    rows=[]
    for stretch in CFG["initial_elongations"]:
        height=1/stretch
        radius=math.hypot(H/2,height)
        dist=2*math.asinh(stretch*H/2)
        y=math.tanh(dist*math.sqrt(zeta)/4)
        beta=(2*(y-y**3/3)/half)**2
        v=math.sqrt(beta/zeta)
        a_edge=(1-y*y)**2
        initial=np.array([1.,-math.log(radius),0.,0.,0.,v*radius])
        coarse=propagate(half,initial,zeta,120)
        fine=propagate(half,initial,zeta,480)
        target=np.array([a_edge,math.log(stretch),H/2])
        assert max(abs(fine[:3]-target))<2e-9
        assert max(abs(coarse-fine))<2e-6
        charge=fine[0]*math.exp(2*fine[1])*fine[5]
        assert abs(charge-v/radius)<2e-9
        pinbeta=zeta*stretch**2
        rows.append(dict(endpoint_stretch=stretch,shape_arc=dist,
                         central_s=initial[1],central_h_slope=initial[5],
                         free_negative_center_acceleration=beta,
                         free_edge_area=a_edge,boundary_traction_over_kappa=charge,
                         fully_held_negative_center_acceleration=pinbeta,
                         fully_held_edge_area=math.cos(half*math.sqrt(.75*pinbeta))**(4/3),
                         endpoint_check_absolute_below=2e-9))
    return dict(end_to_end_h=H,half_length=half,zeta=zeta,rows=rows,
                ratio_center_free=rows[1]["free_negative_center_acceleration"]/rows[0]["free_negative_center_acceleration"],
                ratio_boundary_traction_free=rows[1]["boundary_traction_over_kappa"]/rows[0]["boundary_traction_over_kappa"])


def stable(x):
    if isinstance(x,dict):
        return {k:stable(v) for k,v in x.items()}
    if isinstance(x,list):
        return [stable(v) for v in x]
    if isinstance(x,(np.floating,float)):
        return float(f"{x:.10g}")
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options=parser.parse_args()
    path=HERE/"independent_results.json"
    result=stable(compute())
    if options.check:
        if json.loads(path.read_text(encoding="utf-8"))!=result:
            raise SystemExit("3665 independent mismatch")
        print("3665 independent OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")

