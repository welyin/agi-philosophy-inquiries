"""Spacelike differential arms on one material scalar, matched records, stress and regional entropy."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def image_bound(distance, time, shift, period, width):
    separation=shift-abs(distance)-4*width
    assert separation>time
    s=math.sqrt(separation**2-time**2)
    return width/(151/315)*math.sqrt(math.pi/(2*s))*math.exp(-s)/(math.pi*(1-math.exp(-period)))


def instrument(weight,k,omega,distance,time,volume,spacelike):
    phase=omega*time-k*distance
    variance=float(np.dot(weight,1/(2*omega)))
    cov=float(np.dot(weight,np.cos(phase)/(2*omega)))
    comm=float(np.dot(weight,np.sin(phase)/omega))
    if spacelike:
        assert abs(comm)<1e-13
        comm=0.
    pressure=float(np.dot(weight,(k*np.sin(omega*time)/omega)**2)/(4*volume))
    return dict(variance=variance, real_covariance=cov, commutator_over_i=comm,
                YY=math.exp(-variance)*math.sinh(cov),
                later_X_on_minus_idle=-2*math.exp(-variance/2)*math.sin(comm/4)**2,
                pre_late_pressure_y_minus_x=pressure)


def calculate():
    cfg=read("inputs.json")
    op=read(cfg["original_measurement"])
    region=read(cfg["region_reference"])
    x,y=read(op["geometry"])["rectangles_in_inverse_higgs_mass"]["narrow"]
    z=read(op["normal"])["normal_length_in_inverse_mass"]
    w,delta,d=op["width"],op["pulse_width"],op["y_shift"]
    a,cut=cfg["arm_separation"],cfg["spectral_cut"]
    assert a*2==y
    n=np.arange(-cut,cut+1)
    k=2*np.pi*n/y
    omega=np.hypot(1,k)
    weights=np.sinc(n*w/y)**8/((151/315)*y/w)
    odd=weights*(2*(n%2))
    tail=4*(y/(np.pi*w))**8/(((151/315)*y/w)*7*cut**7)
    assert abs(np.sum(odd)-1)<tail+5e-15
    dv=image_bound(0,0,a,y,w)
    rows={}
    for time in op["anchor_times"]+[cfg["late_extrapolation_time"]]:
        spacelike=time<min(d,a-d)-4*w
        one=instrument(odd,k,omega,d,time,x*y*z,spacelike)
        two=instrument(weights,k,omega,d,time,x*y*z,spacelike)
        rec=dict(one_field=one, two_fields=two)
        if time in op["anchor_times"]:
            dc=image_bound(d,time,a,y,w)
            rec["full_two_pointer_trace_distance_bound"]=dv+dc
            rec["complete_op_cross_arm_spacelike_margin"]=a-d-4*w-4*delta-time
            assert rec["complete_op_cross_arm_spacelike_margin"]>0
            for item in one: assert abs(one[item]-two[item]) < dv+dc+1e-14
        rows[str(time)]=rec
    far=rows[str(cfg["late_extrapolation_time"])]
    far_delta=abs(far["one_field"]["commutator_over_i"]-far["two_fields"]["commutator_over_i"])
    assert far_delta>1e-4
    kappa=cfg["contour_shift"]
    delta_b=op["early_strength"]**2*math.exp(-kappa*(a-4*w))/(2*math.sqrt(1-kappa**2)*(1-math.exp(-kappa*y)))
    previous_region=read("../2886/results.json")["two_field_excess_S2_nats_bracket"]
    old=read(cfg["optics_reference"])
    one_vacuum=[p/2 for p in read("../2880/results.json")["narrow"]["two_scalar_D"]]
    return dict(times=rows, removed_second_vacuum_count=1, mean_work_per_arm_over_m=1/16,
                one_scalar_vacuum_pressure_x_minus_y=one_vacuum,
                arm_overlap_before_write_support=0, one_field_mode_weight_tail_bound=tail,
                earliest_possible_free_arm_meeting=(a-4*w)/2,
                extrapolated_commutator_discrepancy=far_delta,
                variance_cross_arm_bound=dv, whole_half_exponent_difference_bound=delta_b,
                whole_half_excess_S2_difference_bound=delta_b/2,
                one_field_whole_half_excess_S2_bracket_outward=[previous_region[0]-1e-12,previous_region[1]+1e-12],
                upper_source_square_completion_over_m=read("../2882/results.json")["negative_drive_square_completion_bound"],
                inherited_first_order_differential_radar_seconds=old["radar_first_response_s"],
                inherited_first_order_shear_increment_per_s=old["physical_JH_increment_per_s_first_response"],
                half_region_length=read(region["prior_readout"])["half_normal_length_in_inverse_mass"])


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): verify(x,y)
    elif abs(a)<1e-18 and abs(b)<1e-18:
        assert math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-60)
    else:
        assert math.isclose(a,b,rel_tol=1e-11,abs_tol=4e-15)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    payload=calculate()
    path=HERE/"results.json"
    if parser.parse_args().check: verify(payload,read(path))
    else: path.write_text(json.dumps(payload,indent=2)+"\n",encoding="utf8")
    print("2891 single material, matched short-window records, stress and regional S2 PASS")
