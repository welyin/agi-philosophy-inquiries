"""Finite-mode photon thermodynamics, wall-work quadrature and finite reversible-limit protocol."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))
K=P["threshold_K"]
COEFF=3*P["zeta_3"]/(2*np.pi)


def fixed_register(Lmax,Tmax):
    limits=[max(1,math.ceil(K*L*Tmax/np.pi)) for L in Lmax]
    return (np.arange(1,limits[0]+1,dtype=float)[:,None],
            np.arange(1,limits[1]+1,dtype=float)[None,:])


def sizes(reg):
    return [len(reg[0]),reg[1].shape[1]]


def frequencies(reg,L):
    m,n=reg
    return np.pi*np.hypot(m/L[0],n/L[1])


def thermometry(energy,T):
    x=energy/T
    n=1/np.expm1(x)
    free_log=-np.log(-np.expm1(-x))
    entropy=float(np.sum(x*n+free_log))
    thermal_energy=float(np.sum(energy*n))
    z1=float(np.sum(np.exp(-x)))
    one_energy=float(np.sum(energy*np.exp(-x))/z1)
    one_entropy=np.log(z1)+one_energy/T
    log_p_one=np.log(z1)-float(np.sum(free_log))
    assert log_p_one < 0
    return dict(S=entropy,E=thermal_energy,N=float(np.sum(n)),S_one=one_entropy,
                energy_one=one_energy,log_probability_exactly_one=log_p_one,
                min_trace_distance_to_one_photon=-np.expm1(log_p_one))


def snapshot(reg,L,T):
    energy=frequencies(reg,L)
    data=thermometry(energy,T)
    area=float(np.prod(L))
    hx,hy=np.pi/(np.asarray(L)*T)
    y=K-np.hypot(hx,hy)
    assert y>0
    tail=np.pi*np.exp(-y)*(y*y+3*y+3)/(2*hx*hy*(-np.expm1(-y)))
    perimeter=np.pi*T*(L[0]+L[1])/3
    continuum=COEFF*area*T*T
    error=continuum-data["S"]
    assert -1e-10 <= error <= perimeter+tail+1e-9
    mode_sizes=sizes(reg)
    assert mode_sizes[0]*hx>=K and mode_sizes[1]*hy>=K
    assert data["S_one"]<=np.log(np.prod(mode_sizes))+1e-12
    # Independent mean-energy floor using the subrectangle x_m<=1, y_n<=1.
    count=math.floor(1/hx)*math.floor(1/hy)
    low_energy=T*count*np.sqrt(2)/np.expm1(np.sqrt(2))
    assert data["E"]>=low_energy and data["E"]>=energy[0,0]*data["N"]-1e-10
    return {**data,"L":list(L),"T":T,"area":area,"register":mode_sizes,
            "entropy_divided_by_T_squared_area":data["S"]/(area*T*T),
            "one_entropy_divided_by_area":data["S_one"]/area,
            "continuum_leading_entropy":continuum,"actual_entropy_deficit":error,
            "perimeter_bound":perimeter,"omitted_tail_bound":tail,
            "certified_relative_entropy_error":(perimeter+tail)/continuum,
            "mean_energy_bulk_lower_bound":low_energy}


def wall_work(reg,L0,L1,T,order):
    a,b=np.asarray(L0),np.asarray(L1)
    v=np.log(b/a)
    nodes,weights=np.polynomial.legendre.leggauss(order)
    total=0.
    m,n=reg
    for z,w in zip(nodes,weights):
        L=a*np.exp((z+1)*v/2)
        kx=np.pi*m/L[0]
        ky=np.pi*n/L[1]
        energy=np.hypot(kx,ky)
        derivative=-(v[0]*kx*kx+v[1]*ky*ky)/energy
        total+=w*np.sum(derivative/np.expm1(energy/T))/2
    return float(total)


def entropy_production_bound(steps,mode_count,v):
    return steps*mode_count*np.expm1(v/steps)**2/2


def finite_protocol(reg,L0,L1,T,steps):
    v=np.log(np.asarray(L1)/np.asarray(L0))
    assert np.allclose(v[0],v[1])
    e=frequencies(reg,L0)
    n=1/np.expm1(e/T)
    heat,work,relative=0.,0.,0.
    for j in range(1,steps+1):
        L=np.asarray(L0)*np.exp(v*j/steps)
        enew=frequencies(reg,L)
        nnew=1/np.expm1(enew/T)
        heat+=np.sum(enew*(nnew-n))
        work+=np.sum(n*(enew-e))
        # Relative entropy D(old occupation distribution || new) per oscillator.
        x,yp=e/T,enew/T
        relative+=np.sum(np.log(-np.expm1(-x))-np.log(-np.expm1(-yp))+(yp-x)*n)
        e,n=enew,nnew
    begin=thermometry(frequencies(reg,L0),T)
    end=thermometry(e,T)
    sigma=end["S"]-begin["S"]-heat/T
    bound=entropy_production_bound(steps,np.prod(sizes(reg)),max(abs(v)))
    assert abs((end["E"]-begin["E"])-work-heat)<2e-9
    assert -1e-10<=sigma<=bound+1e-10 and abs(sigma-relative)<2e-9
    return {"steps":steps,"wall_work_on":work,"heat_from_ancillas":heat,
            "sum_relative_entropies":relative,"delta_S_minus_Q_over_T":sigma,
            "certified_entropy_production_upper":bound}


def guarantee_steps(mode_count,v,target):
    hi=1
    while entropy_production_bound(hi,mode_count,v)>target:
        hi*=2
    lo=1
    while lo<hi:
        mid=(lo+hi)//2
        if entropy_production_bound(mid,mode_count,v)<=target:
            hi=mid
        else:
            lo=mid+1
    return lo


def path(label,spec):
    L0,L1,T=spec["initial"],spec["final"],spec["temperature"]
    reg=fixed_register(np.maximum(L0,L1),T)
    begin,end=snapshot(reg,L0,T),snapshot(reg,L1,T)
    ds=end["S"]-begin["S"]
    de=end["E"]-begin["E"]
    works=[wall_work(reg,L0,L1,T,k) for k in P["quadrature_orders"]]
    assert abs(works[1]-works[0])<1e-9 and abs(de-works[1]-T*ds)<1e-8
    output={"begin":begin,"end":end,"delta_S":ds,"delta_E":de,"delta_A":end["area"]-begin["area"],
            "wall_work_on":works[1],"quadrature_order_difference":abs(works[1]-works[0]),
            "reversible_heat":de-works[1],"first_law_clausius_residual":de-works[1]-T*ds}
    if label=="isotropic_expansion":
        mode_count=np.prod(sizes(reg))
        v=max(abs(np.log(np.asarray(L1)/L0)))
        runs=[finite_protocol(reg,L0,L1,T,steps) for steps in P["finite_steps"]]
        assert all(a["sum_relative_entropies"]>b["sum_relative_entropies"] for a,b in zip(runs,runs[1:]))
        n=guarantee_steps(mode_count,v,P["target_entropy_production"])
        output["swap_protocol"]=runs
        output["sufficient_steps_from_uniform_bound"]={"target":P["target_entropy_production"],
                "steps":n,"bound":entropy_production_bound(n,mode_count,v),"executed":False}
    return output


def run():
    paths={label:path(label,spec) for label,spec in P["paths"].items()}
    assert abs(paths["area_preserving_shear"]["delta_A"])<1e-12
    assert abs(paths["area_preserving_shear"]["delta_S"])>0.01
    squares=[snapshot(fixed_register([L,L],1),[L,L],1) for L in P["square_sides"]]
    assert all(a["entropy_divided_by_T_squared_area"]<b["entropy_divided_by_T_squared_area"]
               for a,b in zip(squares,squares[1:]))
    assert all(a["one_entropy_divided_by_area"]>b["one_entropy_divided_by_area"]
               for a,b in zip(squares,squares[1:]))
    L=P["scan_square_side"]
    reg=fixed_register([L,L],max(P["scan_temperatures"]))
    temperatures=[snapshot(reg,[L,L],T) for T in P["scan_temperatures"]]
    return {"round":2646,"mu_zero_single_sector_bulk_coefficient":COEFF,"paths":paths,
            "square_scaling_at_T_one":squares,"temperature_control_common_mode_list":temperatures}


def tidy(v):
    if isinstance(v,dict): return {k:tidy(item) for k,item in v.items()}
    if isinstance(v,list): return [tidy(item) for item in v]
    if isinstance(v,(float,np.floating)): return round(float(v),8)
    if isinstance(v,np.integer): return int(v)
    return v


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=tidy(run())
    target=HERE/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8-sig"))==out
    else:
        target.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest()[:12])


if __name__=="__main__":
    main()