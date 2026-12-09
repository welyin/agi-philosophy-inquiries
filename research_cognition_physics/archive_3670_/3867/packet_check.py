"""Enclose two-level interface scattering on an energy interval and size a fresh split-sample test."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def inverse_bloch_root(level, energy, hopping):
    x=(level-energy)/(2*hopping)
    if abs(x)<1:
        return x-1j*np.sqrt(1-x*x)
    assert x>1
    return x+np.sqrt(x*x-1)


def uniform_conditional_bound(p):
    nu,rate,base,J=[p[k] for k in ('nu_over_h_Hz','lambda_Hz','base_gap_Hz','source_hopping_Hz')]
    settings=[]
    for bits in itertools.product((0,1),repeat=9):
        if bits[0]*bits[8]!=1 or any(a*b for a,b in zip(bits,bits[1:])):
            continue
        bonds=np.arange(-4,5)
        levels=rate*bonds**2
        force=np.dot(bits,np.sign(bonds)*np.sqrt(levels*(nu+levels)))
        settings.append(force)
    assert len(settings)==13
    max_force=np.max(abs(np.array(settings)))
    assert max_force <= np.sqrt(8*(nu+8))+1e-10
    min_transmission=1.
    min_sigma=np.inf
    h=0.05
    for force in settings:
        split=np.hypot(nu,2*force)
        right_gap=base+(split-nu)/2
        angle=np.arctan2(2*force,nu)/2
        rotation=np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])
        levels=[0.,split,right_gap,nu+right_gap]
        for energy in np.linspace(-2+h,2-h,40):
            roots=np.array([inverse_bloch_root(e,energy,J) for e in levels])
            matrix=np.block([[np.diag(roots[:2]),-rotation.T],[-rotation,np.diag(roots[2:])]])
            rhs=np.array([2j*roots[0].imag,0,0,0])
            psi=np.linalg.solve(matrix,rhs)
            sigma=min(np.linalg.svd(matrix,compute_uv=False))
            min_sigma=min(min_sigma,sigma)
            # Norm of diagonal M' and norm of b' are each at most .042 per Hz.
            delta=.042*h
            assert sigma>delta
            err=delta*(1+np.linalg.norm(psi))/(sigma-delta)
            speed_ratio_floor=np.sqrt(1-((right_gap+2)/(2*J))**2)
            lower=speed_ratio_floor*max(0.,abs(psi[2])-err)**2
            min_transmission=min(min_transmission,lower)
    return min_transmission,min_sigma


def run():
    stage=HERE.parent
    p=json.loads((stage/'3866/inputs.json').read_text(encoding='utf8'))
    old=json.loads((stage/'3862/results.json').read_text(encoding='utf8'))['finite_source']
    tail=json.loads((stage/'3866/results.json').read_text(encoding='utf8'))['asymptotic_finite_bandwidth_mirror_pair']
    lower,sigma=uniform_conditional_bound(p)
    # Downward/upward rounded coarse design bounds leave float tolerances immaterial.
    bad=np.ceil(1e7*old['one_sided_incoming_energy_or_direction_bad_probability_upper'])/1e7
    # Independent analytic Schur bound on the reflection from the open block.
    shift=.006
    contact_error=.050
    diagonal_error=2*shift+shift**2
    reflection_modulus=(.25+contact_error+diagonal_error)/(2-.325-contact_error-diagonal_error)
    schur_T=1-reflection_modulus**2
    assert schur_T>.96
    t_lower=np.floor(1000*(1-bad)*min(schur_T,lower))/1000
    t_upper=np.ceil(1e10*tail['grouped_transmission_upper_bound'])/1e10
    p_min=.85
    total_port_error=.03
    global_low=p_min*t_lower-total_port_error
    group_high=(1-p_min)+p_min*t_upper+total_port_error
    threshold=(global_low+group_high)/2
    n=math.ceil(math.log(40)/(2*(global_low-threshold)**2))
    return {'endpoint_compatible_patterns':13,'minimum_sampled_matching_singular_value':sigma,
            'interval_grid_lower_on_right_incident_band':lower,
            'analytic_schur_lower_on_right_incident_band':schur_T,
            'finite_packet_collective_conditional_T_lower':t_lower,
            'finite_packet_grouped_conditional_T_upper':t_upper,
            'required_true_joint_endpoint_fraction':p_min,
            'endpoint_lower_if_380_or_more_of_400_and_false_positive_at_most_0p02':
                .95-.02-np.sqrt(np.log(40)/800),
            'energy_port_systematic_total_bound':total_port_error,
            'all_launch_measured_fraction_bounds_global_lower_grouped_upper':[global_low,group_high],
            'decision_threshold':threshold,'new_source_shots_one_sided_error_at_most_0p025':n}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args=parser.parse_args()
    ans=run()
    dest=HERE/'packet_results.json'
    if args.check:
        frozen=json.loads(dest.read_text(encoding='utf8'))
        assert frozen.keys()==ans.keys()
        for k,v in ans.items():
            np.testing.assert_allclose(v,frozen[k],atol=1e-11,rtol=1e-10)
        print("3867 finite packet: 13 interiors, interval scattering and split-sample design checked")
    else:
        dest.write_text(json.dumps(ans,indent=2)+'\n',encoding='utf8')
