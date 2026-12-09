"""Born pair spectrum vs Euclidean Pauli kernel; count charged modes in the actual folded cell."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np


HERE=Path(__file__).resolve().parent


def count(band):
    i=np.eye(2)
    x=np.array([[0.,1.],[1.,0.]])
    z=np.diag([1.,-1.])
    def triple(a,b,c):
        return np.kron(a,np.kron(b,c))
    gamma=[triple(z,i,i),triple(x,z,i),triple(x,x,z)]
    beta=triple(x,x,x)
    th=band["angle"]
    c=2*(math.cos(th)-3*math.sin(th))
    d=band["internal_ratio"]*(math.cos(th)+math.sin(th))
    chain=d*(np.diag(np.ones(3),1)+np.diag(np.ones(3),-1))
    h=np.kron(beta,chain)
    eig,vec=np.linalg.eigh(h)
    masses=sorted(band["masses"])
    records=[]
    for m in masses:
        pos=vec[:,abs(eig-m)<1e-9]
        neg=vec[:,abs(eig+m)<1e-9]
        n=pos.shape[1]
        assert n==neg.shape[1]==8
        weights=[]
        for g in gamma:
            j=np.kron(g,np.eye(4))*c
            current=pos.conj().T@j@neg
            assert np.max(abs(current@current.conj().T-c*c*np.eye(n)))<1e-12
            weights.append(float(np.linalg.norm(current)**2/c**2))
        records.append(dict(mass=m,positive=n,negative=n,dirac_flavors=n//2,axes_current_trace_over_c2=weights))
    r=masses[1]/masses[0]
    assert abs(r-(3+math.sqrt(5))/2)<1e-13
    return records,r


def quadrature(n):
    y,w=np.polynomial.legendre.leggauss(n)
    return (1+y)/2,w/2


def polarization(q2,mass,y,w):
    a=y*(1-y)
    return np.log1p(q2[:,None]*a[None,:]/mass**2)@(2*w*a)


def spectral(mass,y,w,window=None):
    if window:
        a,b=window
        if b<=4*mass**2:
            return 0.
        lo=math.sqrt(max(0.,1-4*mass**2/a))
        hi=math.sqrt(1-4*mass**2/b)
    else:
        lo,hi=0.,1.
    t=lo+(hi-lo)*y
    x=y[:,None]
    k=(x*x*(1-x)/(x*x*(1-t*t)[None,:]+4*mass**2*(1-x)))
    return float((hi-lo)/3*w@(k@(w*t*t*(3-t*t))))


def moments(n,r,window,counts):
    y,w=quadrature(n)
    # x=1-y^2 smooths the endpoint in the Euclidean representation.
    x=1-y*y
    q2=x*x/(y*y)
    weight=2*w*y**3
    pe=polarization(q2,1.,y,w)
    ph=polarization(q2,r,y,w)
    nl,nh=counts
    pn=nl*pe+nh*ph
    coeff=[float(weight@p) for p in [pe,ph]]
    spec=[spectral(m,y,w) for m in [1.,r]]
    assert np.max(abs(np.array(coeff)-spec))<1e-9
    assert abs(coeff[0]-(119/36-math.pi**2/3))<2e-12
    return dict(per_species_euclidean=coeff,per_species_spectral=spec,
                added_coefficient=nl*coeff[0]+nh*coeff[1],
                chain_cubic_coefficient=float(weight@(2*pe*pn+pn*pn)),
                extra_below_3me_slice_coefficient=nl*spectral(1.,y,w,window))


def baseline(inv,old):
    z=1/(math.pi*inv)
    co=[sum(a) for a in old["ordinary_QED_coefficients"]]
    return sum(c*z**k for k,c in enumerate(co,1))+sum(old["hadronic_and_weak"])


def compare(inv,u,old,coef,cfg):
    z=1/(math.pi*inv)
    base=baseline(inv,old)
    nl,nh=3,4
    light,heavy=coef["per_species_euclidean"]
    contrib=[z*z*nl*light,z*z*nh*heavy]
    add=sum(contrib)
    ae=old["trap"]["anomaly"]
    slope=-sum(k*sum(c)*z**k/inv for k,c in enumerate(old["ordinary_QED_coefficients"],1))
    uncertainty=math.sqrt((slope*u)**2+old["ordinary_theory_uncertainty_working_scale"]**2+old["trap"]["u"]**2)
    # Independent robust bound on a compact s and finite x range. For 5<=s<=9 and
    # x<=3/4, K>=1/80, ds/s>=ds/9, R>=11/(9 sqrt(5)).
    floor=z*z*(4/9)*(11/(9*math.sqrt(5)))/80
    pred=base+add
    need=min(0.,ae+cfg["comparison_tolerance_on_anomaly"]-pred)
    return dict(inverse_alpha=inv,inverse_alpha_u=u,ordinary_anomaly=base,trap_minus_ordinary=ae-base,
                ordinary_comparison_u=uncertainty,delta_three_light_four_heavy=contrib,total_added_anomaly=add,
                trial_g_over_2=1+pred,trap_minus_trial=ae-pred,
                finite_cut_s5_to_9=coef["extra_below_3me_slice_coefficient"]*z*z,
                finite_cut_analytic_lower=floor,
                negative_remainder_needed_for_tolerance=need,remainder_fraction=-need/add,
                two_serial_bubbles_subset=z**3*coef["chain_cubic_coefficient"])


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    old=json.loads((HERE/cfg["fixed_background"]).read_bytes())
    band=json.loads((HERE/cfg["calibrated_band"]).read_bytes())[-1]["root"]
    rescale=json.loads((HERE/cfg["mass_rescaling"]).read_bytes())
    assert 1. in rescale["internal_mass_factors"] and min(rescale["internal_mass_factors"])<1e-4
    rows,r=count(band)
    counts=(rows[0]["dirac_flavors"]-1,rows[1]["dirac_flavors"])
    assert counts==(3,4)
    window=cfg["spectral_slice_s_over_me_squared"]
    assert window==[5,9]
    moments_by_order=[moments(n,r,window,counts) for n in cfg["quadrature_orders"]]
    c=moments_by_order[-1]
    assert abs(c["added_coefficient"]-moments_by_order[0]["added_coefficient"])<2e-11
    comp={label:compare(*pars,old,c,cfg) for label,pars in cfg["recoil_alpha_inverse"].items()}
    hall=old["quantum_Hall"]
    factor=2/(4*math.pi*1e-7*hall["old_SI_c"])
    comp["historical_Hall"]=compare(factor*hall["RK_ohm"],factor*hall["u_RK_ohm"],old,c,cfg)
    lo,hi=137.,137.15
    def f(a):
        return baseline(a,old)+c["added_coefficient"]/(math.pi*a)**2-old["trap"]["anomaly"]
    assert f(lo)>0>f(hi)
    for _ in range(55):
        mid=(lo+hi)/2
        if f(mid)>0:
            lo=mid
        else:
            hi=mid
    return dict(folded_states=rows,mass_ratio=r,thresholds_over_me=[2.,2*r],moments=moments_by_order,
                trap_inverse_alpha_if_refitted=(lo+hi)/2,selected_calibrations=comp,
                experimental_g_over_2=1+old["trap"]["anomaly"])


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=5e-12,abs_tol=1e-20)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=run()
    dest=HERE/"results.json"
    if args.check:
        if not close(data,json.loads(dest.read_bytes())):
            raise SystemExit("3492 results mismatch")
        print("3492 check passed")
    else:
        dest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
