"""Spacelike stress transfer in two fixed-charge states to slow and null probes."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def stress_transfers(module, q, cfg):
    state = None
    for size in cfg["radial_steps"]:
        state = module.solve(q,cfg["box_radius"],size,state)
    r,u,s,omega = state
    h = r[0]
    f,phi = u/r,s/r
    def gradient(field):
        samples = np.r_[(4*field[0]-field[1])/3,field,0.]
        return np.gradient(samples,h)[1:-1]
    gradient_energy = gradient(f)**2 + gradient(phi)**2/2
    potential = f*f*(1-phi)**2+phi*phi/2
    kinetic = omega**2*f*f
    density = kinetic+gradient_energy+potential
    pr = kinetic+gradient_energy-potential
    pt = kinetic-gradient_energy-potential
    measure = 4*math.pi*h*r**2
    total = measure@density
    out=[]
    for k in cfg["wavenumbers"]:
        z=k*r
        j0=np.sinc(z/math.pi)
        if k==0:
            j2=np.zeros_like(r)
        else:
            j2=np.empty_like(r)
            small=z<.06
            z2=z[small]**2
            j2[small]=z2/15-z2*z2/210+z2**3/7560
            x=z[~small]
            j2[~small]=(3/x**2-1)*np.sinc(x/math.pi)-3*np.cos(x)/x**2
        energy=(measure*j0)@density
        trace=(measure*j0)@(pr+2*pt)
        longitudinal=measure@(pt*j0+(pr-pt)*(j0-2*j2)/3)
        transverse=measure@(pt*j0+(pr-pt)*(j0+j2)/3)
        assert abs(longitudinal/total)<2e-5
        assert abs((2*transverse+longitudinal-trace)/total)<1e-13
        out.append({"k":k,"F00":energy,"trace_of_spatial_stress":trace,
                    "T_parallel":longitudinal,"T_perpendicular":transverse})
    return out


def compute(cfg):
    # Avoid Python creating bytecode in the frozen input round when run directly.
    sys.dont_write_bytecode=True
    spec=importlib.util.spec_from_file_location("fixed_charge_medium",HERE/cfg["radial_solver"])
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    spectra=[stress_transfers(module,q,cfg) for q in cfg["charges"]]
    records=[]
    for s,b in zip(*spectra):
        a1,a2=s["F00"],b["F00"]
        t1,t2=s["trace_of_spatial_stress"],b["trace_of_spatial_stress"]
        # A null beam flies perpendicular to the measured spatial momentum transfer.
        null_ratio=(a2+b["T_perpendicular"])/(2*(a1+s["T_perpendicular"]))
        slow={}
        for c in cfg["trace_projector_coefficients"]:
            alpha=c/(1-c)
            raw=(a2+alpha*t2)/(a1+alpha*t1)
            recovered=None
            if s["k"]>0:
                recovered=(a2-raw*a1)/(raw*t1-t2)
                assert abs(recovered-alpha)<1e-9
            slow[str(c)]={"combined_over_sum_of_separate_slow":raw/2,
                          "slow_over_null_cross_ratio":raw/(2*null_ratio),
                          "recovered_stress_weight":recovered}
        records.append({"k":s["k"],"null_ratio":null_ratio,"slow_cases":slow})
    return {"source_form_factors":spectra,"transfer_ratios":records}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    res=compute(json.loads((HERE/"inputs.json").read_bytes()))
    out=HERE/"results.json"
    if parser.parse_args().check:
        reference=json.loads(out.read_bytes())
        def matches(a,b):
            if isinstance(a,dict): return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
            if isinstance(a,list): return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
            if a is None: return b is None
            return math.isclose(a,b,rel_tol=1e-6,abs_tol=4e-6)
        assert matches(res,reference)
        subprocess.run([sys.executable, "-B", str(HERE/"transfer_check.py"), "--check"], check=True)
        print("3311 slow and null responses from the same two matter profiles verified")
    else:
        out.write_text(json.dumps(res,indent=2,allow_nan=False)+"\n",encoding="utf8")
