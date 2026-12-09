"""Helium atom--dimer threshold, a symmetrized Jacobi basis and equal-KER geometries."""
import json
import math
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


KIN = 12.1193  # hbar^2/(m4 k_B), kelvin angstrom^2
EV_K = 11604.51812
DIMER = 151.9 * EV_K * 1e-9


def potentials(model, parameter):
    if model == "soft":
        return [(-parameter, 10.03 * .5291772109)]
    ratio = 1.5
    rmin = 5.7 * .5291772109
    depth = .925e-3 * EV_K
    return [(depth * math.exp((rmin/parameter)**2)/(ratio**2-1), parameter),
            (-depth * ratio**2 * math.exp((rmin/(ratio*parameter))**2)/(ratio**2-1),
             parameter*ratio)]


def fit_dimer(model, dimer=DIMER):
    step = .01
    r = np.arange(3601)*step
    kappa = math.sqrt(dimer/KIN)
    # Match the regular radial solution to the declining free wave at r=36 A.
    def mismatch(value):
        v = sum(a*np.exp(-(r/w)**2) for a,w in potentials(model,value))
        z = step**2*(v+dimer)/(12*KIN)
        x, y = 0., step
        for i in range(1,len(r)-1):
            x, y = y, (2*(1+5*z[i])*y-(1-z[i-1])*x)/(1-z[i+1])
        return y-math.exp(-kappa*step)*x
    lo,hi = (.9,1.6) if model=="soft" else (1.2,1.3)
    left = mismatch(lo)
    assert left*mismatch(hi)<0
    for _ in range(44):
        mid=(lo+hi)/2
        if left*mismatch(mid)<0:
            hi=mid
        else:
            lo=mid
    return potentials(model,(lo+hi)/2)


def energies(count, all_terms, dimer=DIMER):
    d,l = np.meshgrid(np.geomspace(.85,235,count),np.geomspace(.95,390,count),indexing="ij")
    a=np.stack([d.ravel()**-2,l.ravel()**-2],axis=-1)
    metric=np.zeros((len(a),len(a)))
    kinetic=np.zeros_like(metric)
    potentials_by_model={m:np.zeros_like(metric) for m in all_terms}
    x,y=a[:,0],a[:,1]
    for direct in [True,False]:
        if direct:
            b0,b1,b2=x,np.zeros(len(a)),y
            multiplicity=1.
        else:
            b0,b1,b2=x/4+9*y/16,-x/2+3*y/8,x+y/4
            multiplicity=2.
        total0,total2=x[:,None]+b0,y[:,None]+b2
        det=total0*total2-b1**2
        inv0,inv1,inv2=total2/det,-b1/det,total0/det
        s=(4*np.sqrt((x*y)[:,None]*(x*y)[None,:])/det)**1.5 * multiplicity/3
        # <A|T|B> in r2-r1 and r3-(r1+r2)/2 coordinates.
        t=3*KIN*(x[:,None]*(inv0*b0+inv1*b1)+.75*y[:,None]*(inv1*b1+inv2*b2))
        variances=[inv0,inv0/4+inv2-inv1,inv0/4+inv2+inv1]
        metric+=s
        kinetic+=s*t
        for m,terms in all_terms.items():
            potentials_by_model[m]+=s*sum(amp*(1+2*v/w**2)**-1.5 for amp,w in terms for v in variances)
    sw,sc=np.linalg.eigh(metric)
    keep=sw>1e-10*sw[-1]
    whitener=sc[:,keep]/np.sqrt(sw[keep])
    out={}
    for m,mat in potentials_by_model.items():
        mat=whitener.T@(kinetic+mat)@whitener
        vals=np.linalg.eigvalsh((mat+mat.T)/2)
        out[m]=dict(E0_mK=1000*float(vals[0]), E1_mK=1000*float(vals[1]),
                    excitation_separation_from_dimer_mK=-1000*(vals[1]+dimer))
    return dict(widths=count, retained_rank=int(keep.sum()), models=out)


def compute():
    binding=1000*DIMER
    sigma_d=13.3*EV_K*1e-6
    gap,sigma_gap=.98,.2
    total=binding+gap
    lengths=dict(atom_dimer_A=math.sqrt(.75*KIN/(gap*1e-3))/2,
                 dimer_A=math.sqrt(KIN/DIMER)/2)
    # Equilateral vs isosceles with R/d=8 at the same Coulomb energy.
    coulomb=14.39965  # eV angstrom
    aspect=8
    norm=1+2/math.sqrt(aspect**2+.25)
    narrow=coulomb*norm  # KER = 1 eV
    out=dict(dimer_mK=binding, dimer_width_mK=sigma_d, trimer_mK=total,
             uncorrelated_width_mK=math.hypot(sigma_d,sigma_gap),
             sum_of_widths_mK=sigma_d+sigma_gap, probability_lengths=lengths,
             future_tail_ratio_at_50A={k:math.exp(-50/value) for k,value in lengths.items()},
             same_1eV_KER=dict(equilateral_edge_A=3*coulomb, dimerlike_short_edge_A=narrow,
                               dimerlike_spectator_height_A=aspect*narrow,
                               equilateral_minimum_fraction=1/3,
                               dimerlike_minimum_fraction_upper_bound=4/(3*aspect*norm)))
    terms={m:fit_dimer(m) for m in ["soft","core"]}
    out["dimer_fitted_terms_K_A"]=terms
    out["trimer_basis"]= [energies(n,terms) for n in [16,23,26,29]]
    out['soft_dimer_input_scan']=[]
    for shifted in [DIMER-sigma_d/1000,DIMER+sigma_d/1000]:
        row=energies(20,{'soft':fit_dimer('soft',shifted)},shifted)['models']['soft']
        out['soft_dimer_input_scan'].append([1000*shifted,row['excitation_separation_from_dimer_mK']])
    for m in terms:
        assert out["trimer_basis"][-1]["models"][m]["excitation_separation_from_dimer_mK"]>0
    return out


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:compare(x[k],y[k])
    elif isinstance(x,(list,tuple)):
        assert len(x)==len(y)
        for a,b in zip(x,y): compare(a,b)
    else:
        assert math.isclose(x,y,rel_tol=2e-5,abs_tol=1e-5),(x,y)


if __name__=="__main__":
    dest=Path(__file__).with_name("independent_results.json")
    result=compute()
    if sys.argv[1:]==["--check"]:
        compare(result,json.loads(dest.read_text(encoding="utf-8")))
        print("3569 independent OK")
    elif not sys.argv[1:]:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        raise SystemExit("use --check or no argument")
