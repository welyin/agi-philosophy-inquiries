"""Independent smooth-interface solution with direct material force integration."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def smooth_scatter(omega, strength, length, width, steps):
    left=-6*width
    right=length+6*width
    dx=(left-right)/steps

    def profile(x):
        u=np.tanh(x/width)
        v=np.tanh((x-length)/width)
        return 1-strength*omega**2*(u-v)/2, -strength*omega**2*(v*v-u*u)/(2*width)

    def gradient(x,state):
        h,q,integral=state
        p,dp=profile(x)
        assert p>0
        return np.array([q/p,-omega**2*h,dp*abs(q/p)**2/4],dtype=complex)

    # Integrate from a purely outgoing right boundary with unit amplitude.
    state=np.array([1.,1j*omega,0.],complex)
    x=right
    for _ in range(steps):
        a=gradient(x,state)
        b=gradient(x+dx/2,state+dx*a/2)
        c=gradient(x+dx/2,state+dx*b/2)
        d=gradient(x+dx,state+dx*c)
        state+=dx*(a+2*b+2*c+d)/6
        x+=dx
    h,q,force_backwards=state
    incident=(h+q/(1j*omega))/2
    reflected=(h-q/(1j*omega))/2
    R=abs(reflected/incident)**2
    trans=1/abs(incident)**2
    force=-force_backwards.real/abs(incident)**2
    assert abs(1-R-trans)<3e-8
    # Boundary profile differs from its zero outside by less than 2e-6 here.
    assert abs(force-omega**2*R)<3e-6
    return float(R),float(force/(omega**2/2))


def run():
    L=np.pi*np.sqrt(3)/4
    rows=[]
    for w,s,width in [(1.,0.,.03),(1.,.25,.06),(1.,.25,.025),(1.,.25,.01),(.65,.31,.025)]:
        R,pressure=smooth_scatter(w,s,L,width,2400)
        rows.append({"omega":w,"coupling":s,"interface_width":width,
                     "reflected_intensity":round(R,8),"mechanical_force_over_incident_flux":round(pressure,8)})
    assert abs(rows[3]["reflected_intensity"]-1/49)<5e-5
    assert abs(rows[3]["reflected_intensity"]-1/49)<abs(rows[1]["reflected_intensity"]-1/49)
    # Field energy from a test profile is positive while the spatial operator
    # remains in the declared band. Flat zero field has no first variation.
    return {"round":2765,"smooth_interface_checks":rows,"sharp_quarter_wave_R":round(1/49,9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    out=HERE/"independent_results.json"
    if args.check:
        assert out.read_bytes()==payload
    else:
        out.write_bytes(payload)
    print("2765 independent",hashlib.sha256(payload).hexdigest()[:12])
