"""Use the Hamiltonian constraint, volume as clock, and two shear charges."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    flights=json.loads((HERE.parent/"../archive_2777_2786/2781/results.json").read_text(encoding="utf8"))
    old=next(t for t in flights["trials"] if t["trial"]==cfg["input_trial"])
    c=cfg["c0"]
    h,p=old["cargo_energy_after"],c*old["momentum_after"]
    rest=np.array([math.sqrt(h*h-p*p),60.])
    total=math.sqrt((h+rest[1])**2-p*p)
    q=p*rest[1]/total
    k=cfg["calibrated_kappa_in_field_units"]/c
    n0=cfg["initial_pairs_per_unit_volume"]
    back=cfg["extra_comoving_rest_energy_density_at_initial_cut"]
    distance=cfg["receiver_comoving_distance"]
    all_rows=[]
    for fraction in cfg["programs_y"]:
        w=np.array([1-fraction,fraction,0.])
        def fields(n,state):
            b=np.r_[state[:2],-sum(state[:2])]
            shear=np.r_[state[2:4],-sum(state[2:4])]*math.exp(-3*n)
            scale=np.exp(n+b)
            energies=np.hypot(rest[:,None],q/scale)
            den=n0*math.exp(-3*n)
            pressure=den*w*(q/scale)**2*np.sum(1/energies,axis=0)
            rho=back*math.exp(-3*n)+den*(np.sum(energies,axis=0)@w)
            H=math.sqrt((k*rho+cfg["cosmological_term"])/3+np.dot(shear,shear)/6)
            return scale,np.r_[shear[:2],(k*math.exp(3*n)*(pressure-pressure.mean()))[:2],1,1/scale]/H
        def step(n,s,dn):
            _,a=fields(n,s)
            _,b=fields(n+dn/2,s+dn*a/2)
            _,cc=fields(n+dn/2,s+dn*b/2)
            _,d=fields(n+dn,s+dn*cc)
            return s+dn*(a+2*b+2*cc+d)/6
        state=np.zeros(8)
        n,dn=0.,.001
        events=[None]*3
        while any(e is None for e in events):
            assert n<1
            nxt=step(n,state,dn)
            for axis in range(3):
                if events[axis] is not None or nxt[5+axis]<distance: continue
                lo,hi=0.,dn
                for _ in range(36):
                    mid=(lo+hi)/2
                    if step(n,state,mid)[5+axis]<distance:lo=mid
                    else:hi=mid
                ev=step(n,state,(lo+hi)/2)
                scales,_=fields(n+(lo+hi)/2,ev)
                events[axis]=[float(ev[4]/c),float(scales[axis]-1)]
            state,n=nxt,n+dn
        all_rows.append(events)
    # Analytic interval independent of either numerical scheme, for fraction=1, Lambda=0.
    theta=math.sqrt(3*k*(back+n0*total))
    U=cfg["clock_length_window"]
    assert -math.expm1(-theta*U)/theta>distance and cfg["cosmological_term"]==0
    J=sum(q*q/np.hypot(rest,q))
    lower=k*n0*J*math.exp(-3*theta*U)
    dz=math.expm1(lower*distance**2/2)
    dt=math.exp(-theta*U-lower*distance**2/2)*lower*distance**3/(6*c)
    final=np.array(all_rows[-1])
    assert final[1,0]-final[0,0]>=dt and final[1,1]-final[0,1]>=dz>0
    return {"readings_from_volume_clock":all_rows,"strict_all_y_delay_lower":dt,"strict_all_y_redshift_gap_lower":dz}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    data=calculate()
    main=json.loads((HERE/"results.json").read_text(encoding="utf8"))
    np.testing.assert_allclose(data["readings_from_volume_clock"],
                               [row["xyz_arrival_time_and_redshift"] for row in main["conditional_continuum_predictions"]],
                               atol=2e-10,rtol=1e-9)
    out=HERE/"independent_results.json"
    if parser.parse_args().write:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        prior=json.loads(out.read_text(encoding="utf8"))
        for key in data: np.testing.assert_allclose(prior[key],data[key],rtol=1e-9,atol=1e-12)
    print("2797: independent volume time and analytic positive lower bounds")
