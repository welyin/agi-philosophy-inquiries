"""Static clock transfer, integrated local focusing, and two positive shell receipts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def integrate(values,x):
    return np.sum((values[:-1]+values[1:])*np.diff(x)/2)


def run():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    r=np.linspace(data["inner"],data["outer"],data["samples"])
    chi=1-2*data["G"]*data["mass"]/r
    # Compact transition with constant geometry in two actual station neighbourhoods.
    t=np.clip((r-5)/4,0,1)
    step=t**3*(10-15*t+6*t*t)
    deriv=30*t*t*(1-t)**2/4
    rows=[]
    for name,psi,dpsi in [("radially_empty",0*step,0*deriv),
                          ("interior_transition",data["lapse_shift"]*step,data["lapse_shift"]*deriv),
                          ("hidden_between_clocks",data["lapse_shift"]*4*step*(1-step),
                           data["lapse_shift"]*4*(1-2*step)*deriv)]:
        lapse=chi*np.exp(2*psi)
        affine_speed=np.sqrt(chi/lapse)
        # Compute the affine second radius derivative from the synthetic geodesic,
        # without using the analytic curvature profile in the difference.
        affine_acc=np.gradient(affine_speed**2,r,edge_order=2)/2
        local_ricci=-2*lapse*affine_acc/r
        direct=2*chi*dpsi/r
        assert np.max(np.abs(local_ricci-direct))<5e-6
        observed=np.sqrt(lapse[0]/lapse[-1])
        predicted=np.sqrt(chi[0]/chi[-1])*np.exp(-integrate(r*local_ricci/chi,r)/2)
        assert abs(predicted-observed)<2e-7
        rows.append({"branch":name,"direct_clock_ratio":round(float(observed),8),
                     "predicted_from_focusing":round(float(predicted),8),
                     "max_internal_log_lapse_shift":round(float(np.max(2*psi)),8),
                     "negative_radial_ricci":bool(np.min(direct)<-1e-5)})
    G=data["G"]
    a=data["mass"]
    k=2*G/data["crossing_radius"]
    u=data["outgoing_pulse"]
    v=data["incoming_pulse"]
    b,c=a-u,a+v
    predicted=a-u+v+k*u*v/(1-k*a)
    assert 0<c-predicted and predicted-b>0
    assert np.isclose((1-k*predicted)*(1-k*a),(1-k*c)*(1-k*b))
    return {"round":2768,"clock_branches":rows,"two_pulse_future_mass":round(predicted,9),
            "post_crossing_positive_energies":[round(predicted-b,9),round(c-predicted,9)]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    out=HERE/"results.json"
    if args.check:
        assert out.read_bytes()==payload
    else:
        out.write_bytes(payload)
    print("2768 main",hashlib.sha256(payload).hexdigest()[:12])
