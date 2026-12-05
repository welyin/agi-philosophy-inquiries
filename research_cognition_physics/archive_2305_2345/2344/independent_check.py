"""Closed work test of the shared two-state control during real-sector fusion and release."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
EYE=np.eye(2,dtype=complex)
X=np.array([[0,1],[1,0]],complex)
Z=np.diag([1.,-1.])


def number(x):
    return 0. if abs(x)<1e-13 else float(f"{float(np.real(x)):.11g}")


def calculate():
    gap_half,k=1.,.6
    x=4.
    offset=1-gap_half+math.hypot(gap_half,k)
    yvals=np.array([6.,4.5,2.25])
    w=np.array([27,10,8])/45.
    t,beta=.5,.5
    rx=math.hypot(gap_half,k*x)
    base=k*x*X-gap_half*Z
    _,v=np.linalg.eigh(base)
    odds=math.exp(-2*beta*rx)
    ground=1/(1+odds)
    rho=(v*[ground,1-ground])@v.conj().T
    cases={}
    for sign in (1,-1):
        weighted_unitary=np.zeros((2,2),complex)
        flips=[]
        numbers=[]
        unconditional_rho=np.zeros((2,2),complex)
        for ww,y in zip(w,yvals):
            ry=math.hypot(gap_half,k*y)
            axis=sign*k*y*X-gap_half*Z
            h=(offset*y+gap_half)*EYE+axis
            es,hv=np.linalg.eigh(h)
            u=(hv*np.exp(-1j*t*es))@hv.conj().T
            weighted_unitary+=ww*u
            unconditional_rho+=ww*(u@rho@u.conj().T)
            transition=abs(np.vdot(v[:,1],u@v[:,0]))**2
            cross=(gap_half*k*(x-sign*y)/(rx*ry))**2
            np.testing.assert_allclose(transition,cross*math.sin(ry*t)**2,atol=1e-14)
            flips.append(transition)
            numbers.append({"sector":int(round(45*ww)),"P_flip_from_ground":number(transition),
                  "gap":number(2*ry),"bare_Z_basis_ground_return":number(abs(hv[0,0])**2)})
        p=w@flips
        p_plus=ground*p
        p_minus=(1-ground)*p
        work=2*rx*(p_plus-p_minus)
        assert math.isclose(work,np.trace(base@(unconditional_rho-rho)).real,abs_tol=1e-13)
        assert math.isclose(p_minus/p_plus,odds,rel_tol=1e-12)
        ret=np.trace(weighted_unitary@rho@weighted_unitary.conj().T).real
        # Explicit physical partner overlap in a 45-label basis, with detector on the whole matter pair.
        grade=np.repeat(np.arange(3),[27,10,8])
        unitaries=[]
        for y in yvals:
            es,hv=np.linalg.eigh((offset*y+gap_half)*EYE + sign*k*y*X-gap_half*Z)
            unitaries.append((hv*np.exp(-1j*t*es))@hv.conj().T)
        amp=sum(unitaries[j] for j in grade)/45
        np.testing.assert_allclose(np.trace(amp@rho@amp.conj().T).real,ret,atol=1e-13)
        cases["common_X" if sign==1 else "sector_twisted_X"]={
               "conditional_flips_and_static_checks":numbers, "unconditional_flip":number(p),
               "P_positive_work":number(p_plus),"P_negative_work":number(p_minus),
               "P_zero_work":number(1-p),"mean_cyclic_work":number(work),
               "joint_original_matter_partners_projection":number(ret)}
    for a,b in zip(*(r["conditional_flips_and_static_checks"] for r in cases.values())):
        assert a["gap"]==b["gap"] and a["bare_Z_basis_ground_return"]==b["bare_Z_basis_ground_return"]
    difference=cases["sector_twisted_X"]["unconditional_flip"]-cases["common_X"]["unconditional_flip"]
    assert difference>.3
    return {"round":2344,"units":"Delta=1; hbar/Delta=1","old_C2_over_CF":x,
            "beta":beta,"hold":t,"energy_unit_offset_B":number(offset),
            "cyclic_work_quantum":number(2*rx),"negative_over_positive_work":number(odds),
            "models":cases,"maximum_flip_probability_effect_of_time_error_0.01":number(.01*math.hypot(1,3.6)),
            "same_control_seen_by_joined_object":True,"heat_into_system_during_isolation":0,
            "joint_original_matter_return_with_perfect_intermediate_sector_record":number(w@w),
            "new_experiment":False}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    arg=cli.parse_args()
    raw=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"independent_results.json"
    if arg.check:
        if out.read_bytes()!=raw:
            raise SystemExit("2344 independent mismatch")
    else:
        with out.open("xb") as fp:
            fp.write(raw)
    print("2344 independent",sha256(raw).hexdigest()[:12])
