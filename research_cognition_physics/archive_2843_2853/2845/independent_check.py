"""Integrating-factor shell constraint, two finite shells and matched-volume bounds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
GRAVITY = (1.22089e19)**-2
R_GEVE = 1.e22
R_METRE = R_GEVE*1.973269804e-16
R_SECONDS = R_GEVE*6.582119569e-25
S = 2.5e17
WAVE = S/1.e-5
J = 1.15875
CENTERS = np.array([5-math.log(3)/2,5+math.log(3)/2])
H = .01
B = 1.e-7
DT = 1.e-7
DX = 1.e-10
EQUIPMENT_MU = 2*GRAVITY*1e41/R_GEVE
EPS_PROFILE = 1.e-14
POINTS = (4.35,4.4,4.5,4.55,5.45,5.5,5.6,5.65)


def smooth(t):
    t = np.clip(t,0,1)
    return t**3*(10-15*t+6*t*t)


def source(x):
    u = 1/(1+np.exp(-2*(x-5)))
    gate = np.zeros_like(x)
    for a,b,c,d in (POINTS[:4],POINTS[4:]):
        gate += smooth((x-a)/(b-a))*smooth((d-x)/(d-c))
    return 2*math.pi*GRAVITY*S*S*x*x*u*(1-u)**2*gate**2


def affine_at(x,order=12):
    """mu(x) = m times the entering total core mass + b; no ODE stepping."""
    coeff, increment = 1., 0.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    cuts = sorted({2., x, *(z for z in POINTS if 2. < z < x)})
    for lo,hi in zip(cuts,cuts[1:]):
        half = (hi-lo)/2
        t = lo+half*(nodes+1)
        int_k = half*(weights @ (source(t)/t))
        # exp(-int_t^hi F(s)/s ds) applied before integrating source(t).
        widths = (hi-t)/2
        sub = t[:,None]+widths[:,None]*(1+nodes)
        tail_k = widths*((source(sub)/sub) @ weights)
        decay = math.exp(-int_k)
        coeff *= decay
        increment = increment*decay + half*(weights @ (source(t)*np.exp(-tail_k)))
    return coeff,increment


def mass(x,c,order=12):
    coeff,const = affine_at(x,order)
    return coeff*J*c+const


def constant_ratio(center,mu):
    nodes, weights = np.polynomial.legendre.leggauss(10)
    positions = center+B*nodes
    masses = weights*positions**2
    return float((masses @ (1-mu/positions)**-.5)/sum(masses))


def p_for_true_shell(center,c):
    nodes,weights = np.polynomial.legendre.leggauss(10)
    x = center+B*nodes
    denom = weights*x**2
    ratio = (denom @ np.array([(1-mass(t,c)/t)**-.5 for t in x]))/sum(denom)
    return ratio/(1+ratio)


def invert(center,p):
    lo,hi=0.,center*.9
    rhs=p/(1-p)
    for _ in range(65):
        mid=(lo+hi)/2
        if constant_ratio(center,mid) < rhs:
            lo=mid
        else:
            hi=mid
    return (hi+lo)/2


def shell_statistics(c):
    delta_masses = []
    delta_intervals = []
    shell_hits = []
    for center in CENTERS:
        mu_values = []
        errors = []
        for pos in (center-H,center+H):
            p = p_for_true_shell(pos,c)
            value = invert(pos,p)
            assert mass(pos-B,c)-EPS_PROFILE <= value <= mass(pos+B,c)+EPS_PROFILE
            eps_p = 1.e-10
            assert 10*(pos+B) >= max(abs(invert(pos,p+sign*eps_p)-value)/eps_p for sign in (-1,1))
            center_and_clock = B+DT+DX
            additive = 10*(pos+B+DX)*eps_p + DX + EPS_PROFILE + EQUIPMENT_MU
            errors.append((mass(pos-center_and_clock,c)-additive,
                           mass(pos+center_and_clock,c)+additive))
            mu_values.append(value)
            shell_hits.append(p)
        delta_masses.append(mu_values[1]-mu_values[0])
        delta_intervals.append((errors[1][0]-errors[0][1],errors[1][1]-errors[0][0]))
    rad = (CENTERS[1]/CENTERS[0])**2
    extra_rad = 2*DX*(1/CENTERS[0]+1/CENTERS[1])+1.e-15
    pair = (rad*(1-extra_rad)*delta_intervals[0][0]/delta_intervals[1][1],
            rad*(1+extra_rad)*delta_intervals[0][1]/delta_intervals[1][0])
    return {"p_for_four_heads":shell_hits,"delta_mu":delta_masses,
            "delta_mu_bounds":delta_intervals,"T":rad*delta_masses[0]/delta_masses[1],
            "T_box":pair,"added_scalar_mu":mass(8.,c)-J*c,
            "total_mu_upper_with_equipment":mass(8.,c)+EPS_PROFILE+EQUIPMENT_MU}


def run():
    old = json.loads((HERE.parent/"../archive_2824_2842/2842"/"results.json").read_bytes())
    relay = json.loads((HERE.parent/"2844"/"inputs.json").read_bytes())
    left,right = old["echo_only_compactness_class_edges"]
    limits = sorted({0., .038,.04,.042, left,right,.318,.32,.322,.40})
    data={str(c):shell_statistics(c) for c in limits}
    def interval(first,last):
        return (min(data[str(first)]["T_box"][0],data[str(last)]["T_box"][0]),
                max(data[str(first)]["T_box"][1],data[str(last)]["T_box"][1]))
    tight_low,tight_high=interval(.038,.042),interval(.318,.322)
    broad_low,broad_high=interval(0.,left),interval(right,.4)
    assert tight_low[0] > tight_high[1] and broad_low[0] > broad_high[1]
    max_source = mass(8.,0.)
    assert max_source > .001 and max_source < .002
    # Error certificate for fast versus averaged mass on 2<=x<=8, all models.
    # |f'_base|<21, |g|<=1, |g'|<41, 0<=mu/x<=1, |mu'|<=.4 on support.
    cross_density = 4*math.pi*GRAVITY*8**2*(2*S*21.001+21.001**2+2.)
    # After averaging, W=(F/2)(1-mu/x) exp(-int_x^b F/(2s) ds).
    # |(x^2 g^2)'| <= 16+2*64*41; |(1-mu/x)'|<=1; integrating factor derivative <=1.
    max_weight = 2*math.pi*GRAVITY*S*S*64
    max_deriv = 2*math.pi*GRAVITY*S*S*(16+2*64*41+2*64)
    fast_error = 6*cross_density + (2*max_weight+6*max_deriv)/(2*WAVE)
    assert fast_error < EPS_PROFILE
    assert max(abs(mass(8.,c,12)-mass(8.,c,18)) for c in limits) < 3.e-15
    r0=relay["handoff_comoving_x"]
    cmax=max(relay["nominal_core_compactness"])+relay["core_compactness_error"]
    transfer=old["electron_box_alternative"]["gate_s"]
    tstop=(2*relay["mirror_radius_fraction"]*(1+relay["mirror_relative_error"])
           +(transfer+relay["extra_central_launch_delay_s"])/R_SECONDS
           +math.asin(math.sqrt(cmax)*r0)/math.sqrt(cmax))
    lo,hi=0.,math.pi
    for _ in range(65):
        a=(lo+hi)/2
        if a+math.sin(a)<2*tstop*math.sqrt(cmax):
            lo=a
        else:
            hi=a
    rmin=r0*(1+math.cos(hi))/2
    dst=relay["collector_areal_radius_over_core"]
    fixed_budget=relay["total_external_compactness_allowance"]
    # Keep the older external allowance; also charge the wall and new heads.
    relay_caps={str(c):data[str(c)]["total_mu_upper_with_equipment"]+fixed_budget for c in (.042,.322)}
    deadlines = {key:R_SECONDS*(tstop/(1-cap/rmin)+dst-rmin+cap*math.log((dst-cap)/(rmin-cap)))
                 for key,cap in relay_caps.items()}
    assert max(deadlines.values())<relay["receiver_run_proper_s"]
    assert data["0.4"]["total_mu_upper_with_equipment"]>rmin
    # Leave its old center echo and three shell heads unchanged. An unchecked
    # relative exposure in the fourth can counterfeit the other wall statistic.
    hot,cold=data["0.32"],data["0.04"]
    pos=CENTERS[0]+H
    p0=hot["p_for_four_heads"][1]
    mfalse=(invert(pos,p0)+hot["delta_mu"][0]*(cold["T"]/hot["T"]-1))
    required_ratio=constant_ratio(pos,mfalse)
    pfalse=required_ratio/(1+required_ratio)
    efficiency=required_ratio/(p0/(1-p0))
    assert pfalse-p0>1.e-8 and efficiency>1
    # Conditional full-sphere collection. Parallel local reduction paths are
    # real extra apparatus; their store, pressure, fidelity and queues are bounded.
    cap=max(relay_caps.values())
    wall_schedules=[]
    for center in CENTERS:
        inner,outer=center-H,center+H
        angular=math.pi*outer/(.9*(1-cap/inner))
        # Both shell heads may feed a receiver on the outer shell, including the
        # full radial handle once. Bound radial and exterior legs conservatively.
        radial=(outer-inner+cap*math.log((outer-cap)/(inner-cap))
                +dst-inner+cap*math.log((dst-cap)/(inner-cap)))
        wall_schedules.append(R_SECONDS*(angular+radial+DT)+.0005)
    assert max(wall_schedules)<relay["receiver_run_proper_s"]
    return {"states":data,"tight_T_classes":[tight_low,tight_high],
            "echo_only_T_classes":[broad_low,broad_high],
            "minimum_echo_only_gap":broad_low[0]-broad_high[1],
            "upper_mass_from_fast_profile_error":fast_error,"equipment_mu_upper":EQUIPMENT_MU,
            "R_metres":R_METRE,"total_thin_layer_metres":2*B*R_METRE,
            "read_duration_seconds_upper":DT*R_SECONDS,"center_uncertainty_metres":DX*R_METRE,
            "exposure_counts_per_head_second_lower":2.e21/(DT*R_SECONDS),
            "pulse_wavelength_m":2*math.pi*R_METRE/WAVE,
            "escape_handoff_min_radius":rmin,"escape_cap_including_old_external_allowance":relay_caps,
            "upper_central_receipt_seconds":deadlines,
            "uncalibrated_one_head_false_T_probability_shift":pfalse-p0,
            "uncalibrated_one_head_relative_exposure_shift":efficiency-1,
            "radial_meeting_in_flat_space_min_seconds":H*R_SECONDS,
            "conditional_angular_collection_plus_receipt_seconds":wall_schedules,
            "equal_exposure_ratio_error_required_near_half":2.e-10,
            "differential_width_error_metres_near_half":2*B*R_METRE*2.e-10,
            "probability_any_statistical_bound_fails_one_state":8*math.exp(-10.),
            "probability_any_statistical_bound_fails_two_states":16*math.exp(-10.)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    text=json.dumps(run(),indent=2,allow_nan=False)+"\n"
    if parser.parse_args().write:
        (HERE/"independent_results.json").write_text(text,encoding="utf-8")
    else:
        print(text,end="")
