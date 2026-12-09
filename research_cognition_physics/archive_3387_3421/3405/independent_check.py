"""Certify the sign at zero conversion by finite integer area sums and test the dark doublet."""
import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent


def sign_certificate():
    nums=[123,155,107,107]
    den=1000
    M=224
    area=runpy.run_path(str(HERE.parent/"3402"/"independent_check.py"))
    b=area["rational_faces"](nums,den,M)
    freq=[Fraction(w,sum(nums)) for w in nums]
    # pi<22/7 bounds the anisotropic closed-walk return probability by 2/R^2.
    assert Fraction(22,7)**4 < 256**2*math.prod(freq)
    x=Fraction(2*sum(nums),den)**2
    tail=2*x**(M+1)/(24*(M+1)*(1-x))
    spatial=2*b["xy"]+b["yz"]
    temporal=b["tx"]+2*b["ty"]
    lo=spatial/(temporal+3*tail)
    hi=(spatial+3*tail)/temporal
    delta=1-Fraction(2*sum(nums),den)
    hs_lower=1-delta/(6*Fraction(nums[0],den))
    assert hi<hs_lower<1
    return {"max_walk_length":2*M,"per_plane_positive_tail_bound":float(tail),
            "partial_gauge_squared_speed":float(spatial/temporal),
            "rigorous_outward_u0_interval":[math.floor(lo*1e6)/1e6,math.ceil(hi*1e6)/1e6],
            "rigorous_singlet_squared_slope_lower":math.floor(hs_lower*1e6)/1e6}


def run():
    a,b,u=.155,.107,.337
    c=(a+2*b)/3
    delta=1-8*c
    unit=np.ones(3)/math.sqrt(3)
    Q=np.eye(3)-np.outer(unit,unit)
    md=math.acosh(1+(delta+u)/(2*c))
    directions={}
    for lab,n in (("100",[1,0,0]),("110",[1,1,0]),("111",[1,1,1]),("123",[1,2,3])):
        n=np.array(n)/np.linalg.norm(n)
        s=sum(n[i]**2*n[j]**2 for i,j in itertools.combinations(range(3),2))
        rad=math.sqrt(max(0,1-3*s))
        lam=[(1-rad)/3,(1+rad)/3]
        # Restrict diagonal direction perturbation to a specified orthonormal dark pair.
        v=np.array([[1,-1,0],[1,1,-2]])/np.sqrt([[2],[6]])
        assert np.max(abs(np.linalg.eigvalsh((v*n**2)@v.T)-lam))<2e-8
        slopes=[md/(c*math.sinh(md))*(b+(a-b)*v) for v in lam]
        directions[lab]={"two_dark_E2_slopes":slopes,"high_to_low_ratio":slopes[1]/slopes[0]}
    k=2*math.pi*4/64
    p=np.array([k,k,0.0])
    shifts=2*(b*np.sum(1-np.cos(p))+(a-b)*(1-np.cos(p)))
    values,modes=np.linalg.eigh(np.diag(delta+shifts)+u*Q)
    energy=np.arccosh(1+values/(2*c))
    time_ports={}
    for name,v in (("x_minus_y",[1,-1,0]),("x_plus_y_minus_2z",[1,1,-2])):
        v=np.array(v)/np.linalg.norm(v)
        weights=(v@modes)**2
        residues=weights/(2*c*np.sinh(energy))
        reads={}
        for t in (1,4,8,12):
            terms=residues*np.exp(-t*energy)
            reads[str(t)]={"effective_energy":float(-math.log(np.dot(terms,np.exp(-energy))/sum(terms))),
                           "singlet_descendant_fraction":float(terms[0]/sum(terms))}
        time_ports[name]={"band_overlap_weights":weights.tolist(),"time_reads":reads}
    assert time_ports["x_minus_y"]["band_overlap_weights"][2]>.99999999
    return {"physical_hops_ats": [c,a,b],"certificate_original_parameters":sign_certificate(),
            "holdout_u":u,"singlet_rest":math.acosh(1+delta/(2*c)),"dark_rest":md,
            "directions":directions,"finite_spatial_side":64,"momentum":p.tolist(),
            "three_energies":energy.tolist(),"actual_reflected_time_ports":time_ports}


def match(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(match(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(match(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-13)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    vals=run()
    path=HERE/"independent_results.json"
    if args.check:
        assert match(vals,json.loads(path.read_text(encoding="utf-8")))
        print("3405 independent root certificate and dark readouts OK")
    else:
        path.write_text(json.dumps(vals,indent=2)+"\n",encoding="utf-8")
