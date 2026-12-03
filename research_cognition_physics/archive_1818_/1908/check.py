"""Neutral heat transfer tested by finite vacuum clocks and differential accelerometers."""

import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf-8-sig"))


def audit_design():
    """Check all spherical polynomial moments through degree five exactly."""
    for exps in itertools.product(range(6), repeat=3):
        degree = sum(exps)
        if degree > 5:
            continue
        if any(j % 2 for j in exps):
            continue  # Both orbit rules and the sphere are reflection invariant.
        left = F(3,5) * F(1,3)**(degree//2)
        left += F(2,15)*sum(all(j==0 for i,j in enumerate(exps) if i!=axis) for axis in range(3))
        numerator = math.prod(math.prod(range(1,j,2)) for j in exps)
        right = F(numerator, math.prod(range(1,degree+2,2)))
        assert left == right
    # First unused zonal harmonic, P6, at the material z axis.
    p6 = lambda x2: (231*x2**3-315*x2**2+105*x2-5)/16
    return F(2,15)*p6(F(1)) + F(4,15)*p6(F(0)) + F(3,5)*p6(F(1,3))


def rule():
    axes = np.vstack((np.eye(3), -np.eye(3)))
    cubes = np.array(list(itertools.product((-1,1), repeat=3)))/math.sqrt(3)
    return np.vstack((axes,cubes)), np.r_[np.full(6,1/15),np.full(8,3/40)]


def outer_error(a, dist, radii, inner_budget, external_budget):
    rm, rp = radii
    u, v = a/rm, rp/dist
    assert 0 < u < 0.1 and 0 < v < 0.1
    i = inner_budget*u**6/(1-2*u*u)
    o = external_budget*v**7/(1-2*v*v)
    return 7*i+6*o, 28*i+15*o


def moments(r, positions, masses):
    directions, weights = rule()
    diff = r*directions[:,None,:]-positions[None,:,:]
    dr = np.sum(diff*directions[:,None,:],axis=-1)
    lengths = np.linalg.norm(diff,axis=-1)
    phi = (-1/lengths) @ masses
    grad = (dr/lengths**3) @ masses
    return weights@phi, weights@grad


def run():
    cfg = read("inputs.json")
    old = read(cfg["thermal_preparation"])
    prep = old["preparation"]
    hot, cold = F(prep["hot_population"]), F(prep["cold_population"])
    p, m = hot*(1-cold), cold*(1-hot)
    e = 2*(math.sqrt(2)-math.sqrt(1+1/1.1**2))
    assert abs(e-old["equation_of_state"]["gap"]) < 1e-10
    assert (p,m)==(F(old["thermal"]["positive_probability"]),F(old["thermal"]["negative_probability"]))
    assert abs(e*float(p-m)-old["actual_gate"]["1.0"]["cold_energy_gain"]) < 1e-10
    coords = cfg["lengths_in_inverse_light_mass"]
    a, dist = coords["source_ball_radius"], coords["minimum_distance_of_changed_external_source"]
    cap = cfg["active_mass_absolute_variation_bounds_in_KG_energy_units"]
    extra = cfg["additional_total_absolute_error_in_mass_units_per_before_after_readout"]
    degree_six = audit_design()
    assert degree_six != 0
    station_offset = cfg["material_station_example"]["station_offset"]
    stations = station_offset*np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]])
    assert min(np.linalg.norm(stations[1:]-stations[0],axis=1))-a > dist
    transferred_rungs = np.array([1,1,-1,-1])
    assert np.sum(transferred_rungs) == 0 and np.all(transferred_rungs@stations == 0)

    # Non-spherical signed source changes. The + and - masses denote differences
    # of two positive stationary preparations. They include an outside source.
    positions = np.array([[7.,3.,4.],[-3.,6.,-5.],[0.,0.,0.],[dist,10.,-21.]])
    masses = np.array([3.,-2.,e-1.,-e])
    out = []
    for r in coords["readout_radii"]:
        h = r*coords["half_arm_fraction"]
        rm, rp = r-h,r+h
        v0,g0 = moments(rm,positions,masses)
        v1,g1 = moments(rp,positions,masses)
        norm_v, norm_g = 1/rm-1/rp, 1/rm**2-1/rp**2
        reconstructed = ((v1-v0)/norm_v,(g0-g1)/norm_g)
        b0,b1 = outer_error(a,dist,(rm,rp),cap["inside"],cap["outside"])
        assert abs(reconstructed[0]-e)<b0 and abs(reconstructed[1]-e)<b1
        assert max(b0,b1)+extra < e/2
        out.append({"r":r,"inner_outer_instrument_positions":[rm,rp],
                    "clock_and_acceleration_geometrical_factors":[norm_v,norm_g],
                    "one_positive_event_raw_clock_and_acceleration_divided_by_G":[e*norm_v,e*norm_g],
                    "finite_design_absolute_mass_error_upper":[b0,b1],
                    "including_other_errors_upper":[b0+extra,b1+extra],
                    "signed_nonspherical_test_reconstructed_mass":list(reconstructed)})

    # Explicit classically controlled compensation at the common dock.
    for c,h0 in itertools.product((0,1),repeat=2):
        direction = h0-c
        stores = (1-direction,1+direction)
        assert min(stores)>=0 and max(stores)<=2 and sum(stores)==2
        assert h0+stores[0]==c+1 and c+stores[1]==h0+1
    alpha = cfg["no_negative_events_test_failure_probability"]
    n = math.ceil(math.log(alpha)/math.log1p(-float(m)))
    assert (1-float(m))**n <= alpha < (1-float(m))**(n-1)
    return {"native_flux":{"hot_population":str(hot),"cold_population":str(cold),"delta_KG":e,
                           "event_probabilities_plus_zero_minus":[str(p),str(1-p-m),str(m)],
                           "mean_heat_KG":e*float(p-m),"positive_to_negative_ratio":str(p/m),
                           "cold_preparation_herald":prep["cold_herald"]},
            "degree_six_zonal_alias":str(degree_six),"instrument":out,
            "closed_relocation":{"number_of_paid_initial_excitation_rungs_before_rejections":2*prep["paid_rungs_per_two_complete_stocks"],
                "energy_dipole_change_norm_without_mirror_in_KG_length_units":float(e*np.linalg.norm(stations[0]-stations[2])),
                "four_station_mirror_dipole_change_norm":0,"independent_heat_samples_per_mirrored_trial":1},
            "nested_raw_clock_ratio":out[0]["clock_and_acceleration_geometrical_factors"][0]/out[1]["clock_and_acceleration_geometrical_factors"][0],
            "nested_raw_acceleration_ratio":out[0]["clock_and_acceleration_geometrical_factors"][1]/out[1]["clock_and_acceleration_geometrical_factors"][1],
            "nested_radial_acceleration_gradient_ratio":8,
            "same_marginal_source_with_cold_always_subset_of_hot":{"plus":str(hot-cold),"minus":"0","mean_heat_KG":e*float(hot-cold)},
            "iid_ready_trials_to_see_a_reverse_event_with_99_percent_probability":n,
            "chance_of_none_at_that_exposure":(1-float(m))**n,
            "hidden_stores":{"total_initial_excitations":2,"events_with_heat_but_zero_net_mass_change_at_both_stations":"all"}}


def portable(data):
    if isinstance(data,float):
        return float(format(data,".11g"))
    if isinstance(data,dict):
        return {k:portable(v) for k,v in data.items()}
    if isinstance(data,list):
        return [portable(x) for x in data]
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    ans=portable(run())
    wire=json.dumps(ans,indent=2,ensure_ascii=False)+"\n"
    if parser.parse_args().check:
        assert ans==read("results.json")
    else:
        (HERE/"results.json").write_text(wire,encoding="utf-8")
    print("1908 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
