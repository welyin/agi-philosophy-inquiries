"""Sequential delivery of the same charge pair after a certified far-edge hit."""
import argparse
import hashlib
import json
from fractions import Fraction
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def rounded(values):
    return np.asarray(values,dtype=float).round(11).tolist()


def path(turn):
    return list(range(turn))+[8+turn]+list(range(4+turn,8))


def occupancy(edges):
    return np.bincount(edges,minlength=13)


def endpoints(flux):
    # Convention: charge = incoming minus outgoing electric flux.
    charge=np.zeros(10,dtype=int)
    for i,value in enumerate(flux):
        if i<8:
            x, y=i%4,i//4
            left=5*y+x
            right=left+1
        else:
            left=i-8
            right=left+5
        charge[left]-=value
        charge[right]+=value
    return charge


def bank_values(m, n, initial):
    return initial+m*m-n*n


def route(witness, route_turn):
    start=occupancy(path(0))
    hit=occupancy(path(4))
    increments=hit-start
    states=[witness+increments]
    for edge in reversed(path(route_turn)):
        final=states[-1].copy()
        final[edge]-=1
        states.append(final)
    return states


def transfer_amplitudes(angles):
    # Forward physical order, measured only at the destination. A miss stays
    # at its departing site and is outside the range of every later pulse.
    wave=np.zeros(6,complex)
    wave[0]=1
    for i,theta in enumerate(angles):
        a,b=wave[i:i+2]
        wave[i],wave[i+1]=cos(theta)*a-1j*sin(theta)*b,cos(theta)*b-1j*sin(theta)*a
    assert abs(np.vdot(wave,wave)-1)<1e-12
    probability=abs(wave[-1])**2
    assert abs(probability-np.prod(np.sin(angles)**2))<1e-12
    return probability


def faulty_batches():
    # Uniform ten-state physical latch at the five return controls. Its two
    # preparations have the same one-contact calibration on the offered batch.
    rows={}
    for name, second_bad in (("shared_inhibition",0),("disjoint_inhibition",1)):
        permissions=[(i!=0,i!=second_bad,True,True,True) for i in range(10)]
        marginal=[Fraction(sum(int(p[j]) for p in permissions),10) for j in range(5)]
        whole=Fraction(sum(all(p) for p in permissions),10)
        assert marginal[:2]==[Fraction(9,10)]*2 and marginal[2:]==[1]*3
        rows[name]={"one_contact_rates":[str(x) for x in marginal],"received_all":str(whole)}
    return rows


def calculate():
    data=read("inputs.json")
    old=read(data["old_ready_and_arrival"])
    original=read(data["fixed_source_protocol"])
    thermal=read(data["thermal_field"])
    star=read(data["two_mobile_stars"])
    old_star=read(data["star_holdout"])
    assert data["return_turn_column"]==4 and original["charge_manhattan_distance"]==5
    cap=thermal["finite_edge_limit"]
    initial,maximum=old["bank_half_K_units_initial_and_max"]
    assert initial==2*cap-1 and maximum==2*initial
    s0=occupancy(path(0))
    s4=occupancy(path(4))
    assert not np.any(s0*s4)
    shifts=route(np.zeros(13,dtype=int),4)
    actual_positions=[]
    for shift in shifts:
        charges=endpoints(s0+shift)
        sites=np.flatnonzero(charges==1)
        if len(sites):
            assert len(sites)==1 and charges[0]==-1 and not charges.sum()
            actual_positions.append(int(sites[0]))
        else:
            assert not charges.any()
            actual_positions.append(0)
        assert np.max(abs(shift))<=1
        for m in range(1-cap,cap):
            n=m+shift
            banks=bank_values(m,n,initial)
            assert np.max(abs(n))<=cap and min(banks)>=0 and max(banks)<=maximum
            assert np.all(n*n+banks==m*m+initial)
    assert actual_positions==[9,4,3,2,1,0] and np.array_equal(shifts[-1],-s0)
    background=s0+(cap-1)*(s4-s0)
    assert np.max(abs(background))==cap-1 and np.array_equal(endpoints(background),endpoints(s0))
    all_candidates=[]
    for j in range(5):
        history=route(background,j)
        balances=[bank_values(background,n,initial) for n in history]
        feasible=all(min(b)>=0 and max(b)<=maximum and np.max(abs(n))<=cap
                     for n,b in zip(history,balances))
        all_candidates.append({"return_turn":j,"feasible":bool(feasible),
                               "smallest_bank":int(min(min(b) for b in balances))})
    assert [r["feasible"] for r in all_candidates]==[False,False,False,False,True]
    # Untuned route competitor on a *different*, nonsaturated allowed sample:
    # both charges arrive; the old strip and bank distinguish a real closed loop.
    clean={}
    for j in (0,4):
        n=route(s0,j)[-1]
        b=bank_values(s0,n,initial)
        assert not endpoints(n).any() and np.all(b+n*n==initial+s0*s0)
        clean[str(j)]={"field_over_K":float(np.dot(n,n)/2),
                       "final_far_flux_minus_reference":int(n[12]-s0[12]),
                       "sum_bank_change_over_K":float(sum(b-initial)/2)}
    # Observable on each actual initial thermal sample.
    sample=s0+3*(occupancy(path(1))-s0)-2*(s4-occupancy(path(3)))
    assert np.dot(sample,sample)==old["nonuniform_source_example_field_energies_in_half_K"][0]
    delta_half=int(np.sum((sample-s0)**2-sample**2))
    assert delta_half==5-2*int(sample@s0)
    g=np.diag(np.ones(4),1)+np.diag(np.ones(4),-1)
    eig,vec=np.linalg.eigh(g)
    U=(vec*np.exp(-1j*pi*eig))@vec.T
    h=abs(U[4,:2])**2
    assert np.max(abs(h-old["read_one_source_0_or_1"]))<1e-11
    eps=data["illustrative_guarded_pulse_angle_error_rad"]
    efficiency=transfer_amplitudes([pi/2-eps]*5)
    assert abs(transfer_amplitudes([pi/2]*5)-1)<1e-12
    assert abs(transfer_amplitudes([.8,1.2,.24,1.3,.62]) -
               np.prod(np.sin([.8,1.2,.24,1.3,.62])**2))<1e-12
    # Upper band and bare hub represent different experimental holdouts.
    detuning=star["hub_detuning_over_K"]
    omega=sqrt(detuning**2+12*star["squared_real_hopping_over_K_squared"])
    z=(omega-detuning)/(2*omega)
    leaf_upper=z/3
    pair_upper=1-(1-leaf_upper)**2
    assert abs(pair_upper-old_star["two_independently_loaded_bare_leaves_at_least_one_upper"])<1e-10
    assert abs(4*z*(1-z)/3-5/64)<1e-12
    tail=old["finite_field_strip_headroom_failure_upper_outward"]
    return {"probability_unit":"per prepared separated thermal pair; on a miss no star read",
            "accepted_baseline_tail_at_most":tail,
            "return_source_positions_vertex_order":actual_positions,
            "far_flux_minus_initial_hit_then_after_first_return":[1,0],
            "number_of_unit_reverse_moves":5,
            "preexisting_half_K_bank_initial_capacity":[initial,maximum],
            "example_fixed_background_shortest_route_audit":all_candidates,
            "clean_same_arrival_different_loop":clean,
            "old_nonuniform_example_net_field_change_over_K":delta_half/2,
            "star_new_bank_inventory_over_K":old_star["field_and_work"]["two_initial_three_spoke_banks_over_K"],
            "actual_return_latch_calibrations":faulty_batches(),
            "receipt_and_both_delivered_given_ready":rounded(h),
            "two_sources_delivered_floor_rounded_down_if_return_error_002":
                [float(np.floor((1-tail)*x*efficiency*1e10)/1e10) for x in h],
            "ideal_cross_test":{"either_upper_dressed":0,"either_upper_bare":round(pair_upper,11),
                "hit_delivery_and_either_upper_without_dressing_given_ready":rounded(h*pair_upper),
                "single_hub_half_period_per_delivered_bare_dressed":[5/64,1/48]},
            "transfer_probability_error_002_lower":round(efficiency,11)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    raw=(json.dumps(calculate(),indent=2)+"\n").encode("utf8")
    result=HERE/"results.json"
    if parser.parse_args().check:
        if result.read_bytes()!=raw:
            raise ValueError("sequential delivery and energy receipt changed")
    else:
        result.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
