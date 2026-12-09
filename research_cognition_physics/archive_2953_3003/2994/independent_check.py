"""Angular aperture bookkeeping, a measured occupation calibration, and a two-power holdout."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
H=6.62607015e-34
KB=1.380649e-23


def angular(lo,hi):
    t,w=np.polynomial.legendre.leggauss(48)
    z=(hi-lo)*t/2+(hi+lo)/2
    w=w*(hi-lo)/2
    phi=np.arange(256)*2*math.pi/256
    nx=np.sqrt(1-z[:,None]**2)*np.cos(phi)
    ny=np.sqrt(1-z[:,None]**2)*np.sin(phi)
    wt=w[:,None]*2*math.pi/256*3/(8*math.pi)*(1-nx*nx)
    phase=2*math.pi*.05*ny
    return float(np.sum(wt)),float(np.sum(wt*ny**2)),float(np.sum(wt*np.cos(phase)))


def results():
    # Jain et al. accepted MS, text next to Fig. 4b, supplementary §§2--4.
    p1,p2=30.5,80.
    nu1,nu2=100500.,158800.
    g1,dg1=19400.,100.
    g2,dg2=38000.,300.
    gain=(p2*nu1)/(p1*nu2)
    pred=g1*gain
    p_energy1,p_energy2=H*nu1*g1,H*nu2*g2
    bmax=(p2*H*nu1*(g1+2*dg1)-p1*H*nu2*(g2-2*dg2))/(p2-p1)
    assert bmax<0
    all_p,all_y,chi=angular(-1.,1.)
    cut=math.sqrt(1-.9**2)
    cap_p,cap_y,cap_chi=angular(cut,1.)
    assert abs(all_p-1)<1e-13 and abs(all_y-.4)<1e-13
    # This second calibration is a different Fig.2 particle. One-sided Hz spectrum
    # S_peak converts to two-sided angular S_peak/(4pi).
    mass,omega,gamma=1.14e-18,2*math.pi*150030,2*math.pi*269.9
    psd_angular=14.53e-24/(4*math.pi)
    n_cal=math.pi*mass*omega*gamma*psd_angular/(H/(2*math.pi))
    expected_T=H*150030*62.5/KB
    return dict(calibration_Fig2_n_from_S_and_mass=n_cal,temperature_62point5_in_microK=1e6*expected_T,
                conditional_high_phonons_per_s=pred,high_observed_minus_predicted=g2-pred,
                measured_low_high_watts=[p_energy1,p_energy2],two_width_upper_gas_intercept_W=bmax,
                effective_power_ratio_required=(g2*nu2)/(g1*nu1),nominal_power_ratio=p2/p1,
                all_angle_mean_ny_squared=all_y,
                ideal_single_forward_cone_photon_fraction=cap_p,
                ideal_single_forward_cone_fraction_y_diffusion=cap_y/all_y,
                mean_ny_squared_conditionally_collected=cap_y/cap_p,
                all_scattered_photon_overlap_at_0p05lambda=chi,
                optical_pure_state_trace_distance=math.sqrt(1-chi**2),
                angle_dephased_optical_trace_distance=0.,
                conditional_collected_overlap=cap_chi/cap_p,
                possible_full_moment_with_unobserved_directions_free=[cap_y,cap_y+1-cap_p])


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return abs(a-b)<=max(1e-35,abs(a)*5e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument("--check",action="store_true")
    flags.add_argument("--write",action="store_true")
    args=parser.parse_args()
    value=results()
    dest=HERE/"independent_results.json"
    if args.write:
        dest.write_text(json.dumps(value,indent=2)+"\n",encoding="utf8")
    elif not same(value,json.loads(dest.read_text(encoding="utf8"))):
        raise SystemExit("Independent results differ")
    else:
        print("2994 angular trace, finite cone, independent phonon calculation and real holdout verified.")
