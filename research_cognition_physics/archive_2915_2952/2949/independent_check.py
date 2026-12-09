"""Closed recoil paths by free flight and kicks, plus independent force and translated-ring phases."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def simpson(array,step):
    return float(step/3 * (array[0]+array[-1]+4*array[1:-1:2].sum()+2*array[2:-1:2].sum()))


def profile(c,n,shift=0.,npts=4096):
    T,g=c["T_s"],c["g_m_s2"]
    mass, hbar=c["atom_mass_kg"],c["hbar_Js"]
    v=n*2*math.pi*hbar/(c["lambda_m"]*mass)
    gm=c["M_kg"]*c["G_SI"]
    rad=c["R_m"]
    # Each row touched by exactly three specified impulses. Final readout matches velocity and position.
    signs=(1,-1)
    records={}
    for src,Z0 in zip(("near","far"),c["source_positions_m"]):
        for cloud,b in zip(("top","bottom"),(c["baseline_m"],0.)):
            integral=impulse=pos_slip=vel_slip=0.
            end=[]
            for arm in range(2):
                z=c["unperturbed_lower_apex_m"]-.5*g*T*T+b
                velocity=g*T
                impulses=((v,-v,v),(0.,v,0.))[arm]
                for seg in range(2):
                    velocity+=impulses[seg]
                    u=np.arange(npts+1)*T/npts
                    d=z+velocity*u-.5*g*u*u-(Z0+shift)
                    offset=(rad*rad+d*d)**.5
                    potential=-gm/offset
                    force_on_atom=-mass*gm*d/offset**3
                    integral-=signs[arm]*mass/hbar*simpson(potential,T/npts)
                    impulse-=signs[arm]*simpson(force_on_atom,T/npts)
                    vel_slip+=signs[arm]*simpson(force_on_atom/mass,T/npts)
                    pos_slip+=signs[arm]*simpson((2*T-seg*T-u)*force_on_atom/mass,T/npts)
                    z+=velocity*T-.5*g*T*T
                    velocity-=g*T
                end.append((z,velocity+impulses[2]))
            assert max(abs(x-y) for x,y in zip(*end))<2e-14
            records[src+"_"+cloud]=dict(phase=integral,branch_source_impulse_Ns=impulse,
                 first_order_atom_arm_opening_m=pos_slip,first_order_final_velocity_opening_m_s=vel_slip)
    def sum4(key):
        return records["near_top"][key]-records["near_bottom"][key]-records["far_top"][key]+records["far_bottom"][key]
    return records,sum4("phase"),sum4("branch_source_impulse_Ns")/hbar


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    c=cfg["prospective_ring"]
    result={}
    for order in (10,20,30):
        rec,phase,force=profile(c,order)
        assert abs(phase-profile(c,order,npts=2048)[1])<1e-9
        d=.000005
        deriv=(profile(c,order,d)[1]-profile(c,order,-d)[1])/(2*d)
        assert abs(deriv-force)<1e-6
        pos=profile(c,order,.005)[1]; neg=profile(c,order,-.005)[1]
        result[str(order)]={"phase":phase,"dphase_force_rad_per_m":force,
                     "five_micron_centered_derivative":deriv,
                     "phase_plus_5mm":pos,"phase_minus_5mm":neg,
                     "translated_average_force_over_hbar":(pos-neg)/.01,"branches":rec}
    hw=.075 # round up the independently specified total per phase
    derivative_hw=2*hw/.01
    assert result["30"]["translated_average_force_over_hbar"]>derivative_hw
    return {"rings":result,"two_reading_five_mm_average_error_per_m":derivative_hw,
            "assumed_each_phase_max_error_rad":hw}


def check(actual,saved):
    if isinstance(actual,dict):
        assert actual.keys()==saved.keys()
        for k in actual:check(actual[k],saved[k])
    else:
        atol=5e-41 if abs(actual)<1e-30 else 2e-10
        assert math.isclose(actual,saved,abs_tol=atol,rel_tol=1e-9),(actual,saved)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    args=parser.parse_args()
    data=calculate()
    target=HERE/"independent_results.json"
    if args.write:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    else:
        check(data,json.loads(target.read_bytes()))
        print("2949: kicked trajectories, independent force, finite shifted phases and closure audited")
