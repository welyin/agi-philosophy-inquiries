"""Isothermal curvature and finite fixed-number half-filled work of the compensated bright sea."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def functions(y):
    r=math.sqrt(y)
    return r*(1+r)**2/4, y**.25*(1-r)/2


def spectrum(k,angle):
    f=2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k))
    x,y,z=np.ix_(f,f,f)
    return np.sqrt(x*x+y*y+z*z)


def rotor_response(gap,temp,field=0.):
    l=np.arange(-24,25)
    w=np.exp(-gap*(l-field)**2/temp)
    return 1-2*gap*np.dot((l-field)**2,w)/(temp*w.sum()),-temp*math.log(w.sum())


def bulk(order,angle):
    nodes,one=np.polynomial.legendre.leggauss(order)
    k=np.pi*(nodes+1)/4
    w=(one[:,None,None]*one[None,:,None]*one[None,None,:])/8
    e=spectrum(k,angle)
    mean=lambda a: float(np.sum(a*w))
    comp=2*mean(e)
    gap=.15
    gamma=math.sqrt(comp/gap)
    rows=[]
    for temp in (.025,.05,.1,.2):
        weights=np.exp(-e/temp)
        delta=4*mean(e*weights/(1+weights))
        susceptibility=4*mean((e**2/temp)*weights/(1+weights)**2)
        rot,_=rotor_response(gap,temp)
        curv=delta/8-susceptibility
        def fenergy(y,free):
            bright,dark=functions(y)
            thermal=-4*temp*mean(np.log1p(np.exp(-bright*e/temp)))
            if free:
                return -comp*dark**2+thermal+rotor_response(gap,temp,gamma*dark)[1]
            return thermal
        h=.04
        def work(step,free):
            return (fenergy(1+step,free)+fenergy(1-step,free))/2-fenergy(1,free)
        finite_difference=2*work(.0002,False)/.0002**2
        assert abs(finite_difference-curv)<1e-6
        rows.append(dict(temperature=temp,delta_thermal_energy=delta,thermal_energy_susceptibility=susceptibility,
                         their_ratio=susceptibility/delta,fixed_entropy_or_frozen_curvature=delta/8,
                         isothermal_locked_rotor_curvature=curv,rotor_curvature_fraction=rot,
                         isothermal_released_rotor_curvature=curv+(rot-1)*comp/8,
                         finite_balanced_locked_work=work(h,False),finite_balanced_equilibrated_rotor_work=work(h,True)))
    return dict(order=order,zero_temperature_compensator=comp,rotor_gap=gap,rotor_gamma=gamma,states=rows)


def canonical(e,temp,scale):
    # At exact half filling particle and hole multiplicities agree; coefficients
    # of equal power are paired. Compute energy mean and variance in those sectors.
    levels=np.repeat(e.ravel(),2)
    z=np.zeros(len(levels)+1)
    z[0]=1.
    first=np.zeros_like(z)
    second=np.zeros_like(z)
    for val in levels:
        weight=math.exp(-scale*val/temp)
        second[1:]+=weight*(second[:-1]+2*val*first[:-1]+val**2*z[:-1])
        first[1:]+=weight*(first[:-1]+val*z[:-1])
        z[1:]+=weight*z[:-1].copy()
    partition=z@z
    u=2*np.dot(z,first)/partition
    var=2*(np.dot(z,second)+np.dot(first,first))/partition-u*u
    return -temp*math.log(partition)/e.size,u/e.size,var/(e.size*temp)


def finite(angle):
    length=6
    k=2*np.pi*(np.arange(length)+.5)/length
    e=spectrum(k,angle)
    temp=.45
    base,delta,response=canonical(e,temp,1.)
    works=[]
    for h in (.04,.005,.0005):
        costs=[]
        for y in (1-h,1+h):
            bright,_=functions(y)
            costs.append(canonical(e,temp,bright)[0])
        work=sum(costs)/2-base
        works.append(dict(step=h,paired_block_work_per_site=work,inferred_curvature=2*work/h**2))
    curvature=delta/8-response
    assert abs(works[-1]["inferred_curvature"]-curvature)<2e-6
    return dict(length=length,temperature=temp,physical_fermions=2*e.size,single_particle_orbitals=4*e.size,
                compensator_calibrated_to_box=2*float(e.mean()),thermal_energy=delta,
                isothermal_curvature=curvature,frozen_curvature=delta/8,balanced_strokes=works)


def run():
    angle=json.loads((HERE.parent/"../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]["angle"]
    v=2*(math.cos(angle)-3*math.sin(angle))
    records=[bulk(n,angle) for n in (40,64)]
    assert abs(records[0]["states"][0]["their_ratio"]-records[1]["states"][0]["their_ratio"])<2e-5
    return dict(thermal_work_engineering_stroke=.04,dirac_T4_prefactor=14*math.pi**2/(15*v**3),
                meshes=records,canonical_half_filled_box=finite(angle))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b): compare(p,q)
    else: assert math.isclose(a,b,rel_tol=3e-7,abs_tol=6e-12),(a,b)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=run()
    path=HERE/"independent_results.json"
    if args.check:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3461 independent")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
