"""Positive spectral tails, a continuum truncation witness, and Cs optical tests."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def well():
    n=np.arange(1,4)
    i,j=n[:,None],n[None,:]
    odd=(i+j)%2==1
    x=np.diag(np.full(3,.5))
    x[odd]=(-8*i*j/(math.pi**2*np.where(odd,(i*i-j*j)**2,1)))[odd]
    h=np.diag(n*n)
    c=h@x-x@h
    r=np.eye(3)/math.pi**2-(x@c-c@x)/2
    witness=np.array([1.,0.,-1/8])
    witness/=np.linalg.norm(witness)
    assert np.all(np.diag(r)>0) and witness@r@witness<0
    return dict(energy_units="E1 times L squared", spectrum=np.linalg.eigvalsh(r).tolist(),
                diagonal=np.diag(r).tolist(), determinant_13=float(np.linalg.det(r[np.ix_([0,2],[0,2])])),
                explicit_witness=float(witness@r@witness),
                full_sum=1/math.pi**2)


# Equation uses vacuum energies. hc/Eh in nm = 1e7 / (Eh/hc in reciprocal centimetres).
INV_CM_PER_HARTREE=219474.63136
HC_OVER_HARTREE_NM=1e7/INV_CM_PER_HARTREE
FINE_NUMBERS=np.array([11178.2686,11732.3079])
CUT=21760/INV_CM_PER_HARTREE  # below the lower 7P fine centroid, allowing sublevel shifts
C=299792458.
EPS0=8.8541878188e-12
ME=9.1093837139e-31
Q=1.602176634e-19
# Young et al. PRA 50, 2174 (1994) and Rafac et al. PRA 60, 3648 (1999).
EXPERIMENTS={"Young1994":([34.75,30.41],[.07,.10]),"Rafac1999":([35.07,30.57],[.10,.07])}


def oscillator(t):
    wavelengths_m=.01/FINE_NUMBERS
    return EPS0*ME*C/(2*math.pi*Q**2)*wavelengths_m**2*np.array([1.,2.])/(t*1e-9)


def zero_of_alpha(energies, strengths, remainder, upper):
    def alpha(w):
        r=remainder/(1-(w/CUT)**2) if upper else remainder
        return sum(strengths/(energies**2-w**2))+r
    lo,hi=energies
    for _ in range(64):
        mid=(lo+hi)/2
        if alpha(mid)>0:
            hi=mid
        else:
            lo=mid
    return HC_OVER_HARTREE_NM/((lo+hi)/2)


def optical():
    e=FINE_NUMBERS/INV_CM_PER_HARTREE
    # All allowed near-IR hyperfine components from F=3 lie within +-7 GHz of the fine centroids.
    # Envelope only: positive component weights need not be guessed; each pole is monotone in E.
    margin=7e9/(C*100*INV_CM_PER_HARTREE)
    static,s_width=401.0,.6
    cases={}
    for name,(tc,tw) in EXPERIMENTS.items():
        t,w=np.array(tc),np.array(tw)
        f=oscillator(t)
        residual=static-sum(f/e**2)
        frows=[]; rrows=[]; envelopes=[]
        for sign in itertools.product((-1,1),repeat=2):
            fs=oscillator(t+w*np.array(sign))
            frows.append(sum(fs))
            for sa in (-1,1):
                for energy_sign in (-1,1):
                    ep=e+energy_sign*margin
                    # Fixed fine-structure line strength: f scales with each sublevel transition energy.
                    fs_shifted=fs*ep/e
                    # For each positive line, the static contribution decreases and the dynamic
                    # contribution E/(E^2-w^2) decreases as E increases on either side of its pole.
                    rlo=static+sa*s_width-sum(fs/(e-margin)/e)
                    rhi=static+sa*s_width-sum(fs/(e+margin)/e)
                    rrows.extend([rlo,rhi])
                    for positive,tail in [(False,rlo),(True,rhi)]:
                        envelopes.append(zero_of_alpha(ep,fs_shifted,tail,positive))
        cases[name]=dict(f_lines=f.tolist(),f_sum=float(sum(f)),f_sum_one_width=[min(frows),max(frows)],
                         contributions_to_static=(f/e**2).tolist(),missing_static=residual,
                         missing_static_box=[min(rrows),max(rrows)],
                         positive_tail_fsum_min_central=residual*CUT**2,
                         positive_tail_fsum_min_box=min(rrows)*CUT**2,
                         conditional_tuneout_fine_centroid_nm=[zero_of_alpha(e,f,residual,False),
                                                               zero_of_alpha(e,f,residual,True)],
                         conditional_tuneout_extended_nm=[min(envelopes),max(envelopes)])
    return dict(stationary_ground_Cs=cases, static_fountain_au=[401.,.6],
                measured_F3_scalar_tuneout_nm=[880.21790,.00040,.00008],
                conservative_hyperfine_half_window_GHz=7,
                cut_energy_cm_inverse=21760,
                three_state_infinite_well=well())


def equivalent(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(equivalent(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(equivalent(a,b) for a,b in zip(x,y))
    if isinstance(x,str):
        return x==y
    return math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-11)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--write",action="store_true")
    g.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=optical()
    output=HERE/"independent_results.json"
    if args.check:
        assert equivalent(result,json.loads(output.read_text(encoding="utf-8")))
        print("3086 positive moment tail, time-of-flight and independent tune-out, coherent-box counterexample verified")
    elif args.write:
        output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        print(json.dumps(result,indent=2))
