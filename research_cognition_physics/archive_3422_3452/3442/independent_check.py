"""Uniform pair-addition spectrum below the superfluid saddle of the two-mass insulator."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def load_material():
    r=json.loads((HERE.parent/"../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]
    return r["angle"], list(sorted(r["masses"]))


def energy_arrays(k2,masses):
    return [np.sqrt(k2+m*m) for m in masses]


def dispersion(k,theta):
    return 2*(math.cos(theta)*np.sin(k)-math.sin(theta)*np.sin(3*k))


def duffy(n,theta,masses):
    p,w=np.polynomial.legendre.leggauss(n)
    p=(p+1)/2
    w=w/2
    x,y,z=np.meshgrid(p,p,p,indexing="ij")
    w3=w[:,None,None]*w[None,:,None]*w[None,None,:]
    args=(x,x*y,x*y*z)
    k2=sum(dispersion((math.pi/2)*p,theta)**2 for p in args)
    weights=6*w3*x*x*y
    assert abs(weights.sum()-1)<2e-13
    return k2,weights,energy_arrays(k2,masses)


def periodic(n,theta,masses):
    p=np.arange(n)
    q=math.pi*np.where(p<n/2,p,p-n)/n
    f=dispersion(q,theta)**2
    k2=f[:,None,None]+f[None,:,None]+f[None,None,:]
    return k2,1/n**3,energy_arrays(k2,masses)


def integrals(s,quadrature,masses):
    k2,weights,energies=quadrature
    values=derivative=0.
    for m,e in zip(masses,energies):
        # Keep k^2 explicit to integrate the continuum limit s=(2m_light)^2.
        diff=4*k2+(4*m*m-s)
        values+=np.sum(weights*(4*e/diff))
        derivative+=np.sum(weights*(4*e/diff**2))
    return float(values),float(derivative)


def pole(g,quad,masses,threshold):
    lo=0.
    hi=threshold**2
    assert integrals(lo,quad,masses)[0]<1/g
    for _ in range(56):
        mid=(lo+hi)/2
        if integrals(mid,quad,masses)[0]<1/g:
            lo=mid
        else:
            hi=mid
    wp=math.sqrt((lo+hi)/2)
    val,diff=integrals(wp*wp,quad,masses)
    assert abs(val*g-1)<3e-8
    return {"omega":wp,"binding_below_free_pair_edge":threshold-wp,
            "positive_frequency_pair_weight_per_copy_site":1/(2*wp*g*g*diff)}


def results():
    theta,masses=load_material()
    edge=2*masses[0]
    grids=[]
    poles=[]
    for n in (18,28,40):
        q=duffy(n,theta,masses)
        inv_gc,ct=integrals(0.,q,masses)
        inv_bind=integrals(edge**2,q,masses)[0]
        gc=1/inv_gc
        gb=1/inv_bind
        grids.append({"duffy_order":n,"g_bind":gb,"g_c":gc,"g_bind_over_g_c":gb/gc,
                     "temporal_pair_kernel_coefficient":ct})
        if n==40:
            for ratio in (.980,.995):
                assert gb<ratio*gc<gc
                row=pole(ratio*gc,q,masses,edge)
                row["g_over_gc"]=ratio
                row["quadratic_low_frequency_prediction"]=math.sqrt((1/(ratio*gc)-inv_gc)/ct)
                poles.append(row)
    assert abs(grids[-1]["g_bind"]-grids[-2]["g_bind"])<1e-9
    weak=.80*gb
    boxes=[]
    for n in (16,24,36,54):
        row=pole(weak,periodic(n,theta,masses),masses,edge)
        row.update({"momenta_per_axis":n,"relative_rbz_volume":n**3,
                    "volume_times_binding":n**3*row["binding_below_free_pair_edge"],
                    "volume_times_weight":n**3*row["positive_frequency_pair_weight_per_copy_site"]})
        boxes.append(row)
    assert boxes[-1]["binding_below_free_pair_edge"] < boxes[0]["binding_below_free_pair_edge"]/25
    return {"normalization":"uniform physical pair correlator per copy and per original spatial site",
            "masses_light_heavy":masses,"normal_pair_continuum_edge":edge,"threshold_grids":grids,
            "isolated_poles_in_uncondensed_phase":poles,"below_threshold_g":weak,
            "finite_periodic_boxes_below_binding_coupling":boxes}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,str): assert a==b
    else: assert math.isclose(a,b,rel_tol=3e-8,abs_tol=1e-11)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=results()
    path=HERE/"independent_results.json"
    if args.check:
        compare(data,json.loads(path.read_text(encoding="utf-8")))
        print("3442 independent uniform pair spectrum verified")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
