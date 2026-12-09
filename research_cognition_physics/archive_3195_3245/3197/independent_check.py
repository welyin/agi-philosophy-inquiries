"""Ce2Zr2O7: same-velocity neutron/heat cross-check, finite harmonic modes."""
import argparse
import json
from math import pi
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("independent_results.json")
R = 8.314462618
KB = 0.08617333262  # meV/K
D = 0.0028  # meV; selected from neutron fits, not calorimetry
# Independent TU Wien data, fig5.dat. First/selected intermediate/last reading below 50 mK.
DATA = [
    [0.01965,0.00242705,0.03391757,0.00678348],
    [0.03197,0.00158128,0.21618737,0.03723991],
    [0.03660,0.00142016,0.48525418,0.07984797],
    [0.04712,0.00255817,0.79847381,0.11988968],
]


def zeta_grid(n):
    # A cube spanning two conventional reciprocal cells per axis also covers
    # the fcc reciprocal primitive cell an integer number of times.
    c = np.cos(-pi + 2*pi*(np.arange(n)+0.5)/n)
    x,y,z = c[:,None,None],c[None,:,None],c[None,None,:]
    return 2*np.sqrt(np.maximum(0,3-x*y-y*z-z*x))


def oscillator(x):
    e = np.exp(-x)
    return x*x*e / (-np.expm1(-x))**2


def heat(z,temp,w):
    eps = D*z*np.sqrt(1+w*z*z)
    return float((R/2)*np.mean(oscillator(eps/(KB*temp))))


def monotone_root(func,lo,hi):
    assert func(lo)*func(hi)<0
    for _ in range(43):
        mid=(hi+lo)/2
        if func(mid)>0:
            lo=mid
        else:
            hi=mid
    return (hi+lo)/2


def calculate():
    z=zeta_grid(52)
    fine=zeta_grid(68)
    T0,_,C0,_=DATA[1]
    w=monotone_root(lambda value: heat(z,T0,value)-C0,0,15)
    rows=[]
    for t,dt,cv,dc in DATA:
        floor=R/2*oscillator(4*D/(KB*t))
        floor_low=R/2*oscillator(4*D/(KB*(t-dt)))
        # Even putting all the other modes at infinite energy can't reduce C below this subset.
        fmax=(cv+dc)/floor_low
        necessary=monotone_root(lambda E: R/2*oscillator(E/(KB*(t-dt)))-(cv+dc),0.001,0.1)
        v=heat(z,t,w)
        assert abs(v-heat(fine,t,w))<2e-6
        rows.append(dict(T_K=t, T_error_K=dt, C_observed=cv, C_error=dc,
                         gaussian_lattice_C=heat(z,t,0), closed_band_floor_C=floor,
                         floor_at_reported_lower_T=floor_low, max_fraction_in_band_one_width=fmax,
                         min_required_top_meV_one_width=necessary,
                         one_calorimeter_calibrated_C=v))
    B=R*pi*pi/60*(KB/D)**3
    return dict(neutron_fit_hbar_c_over_a_meV=D,heat_cubic_fit_B=7601,
                neutron_continuum_B=B,ratio_pred_to_observed_B=B/7601,
                mode_count_normalization="R per mole Ce; two harmonic branches per four Ce in the primitive cell",
                fitted_extra_gradient_W_over_K=w,
                experiment_neutron_FWHM_meV=0.035,
                plain_lattice_top_meV=4*D, adjusted_lattice_top_meV=4*D*np.sqrt(1+16*w),
                data=rows)


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return float(f"{x:.8g}") if isinstance(x,(float,np.floating)) else x


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=clean(calculate())
    if args.check:
        assert out==json.loads(OUT.read_text(encoding="utf-8"))
        print("3197 independent finite-band heat and neutron holdout verified")
    else:
        OUT.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
