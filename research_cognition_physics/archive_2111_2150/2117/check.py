"""Exact finite acoustic-sheet calorimetry under a parent-conditioned geometric stroke."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ZETA3 = 1.2020569031595943


def frequencies(nx, ny, vx, vy, ax, ay):
    sx = (vx/ax)*np.sin(math.pi*np.arange(nx)/nx)
    sy = (vy/ay)*np.sin(math.pi*np.arange(ny)/ny)
    return (2*np.hypot(sx[:,None], sy[None,:])).reshape(-1)[1:]


def thermo(w, temp):
    x = w/temp
    n = 1/np.expm1(x)
    s = x*n - np.log(-np.expm1(-x))
    return float(np.sum(s)), float(np.sum(x*x*n*(1+n))), float(np.sum(w*n))


def finite_swap_heat(w, temp, rho, batches, limit):
    """Each new matched Gibbs ancilla is swapped only after its work stroke."""
    previous = 0.0
    heat = 0.0
    for step in range(batches + 1):
        omega = w * rho**(-step / batches)
        x = omega / temp
        tail = np.exp(-(limit+1)*x)
        n = 1/np.expm1(x) - (limit+1)*tail/(1-tail)
        if step:
            heat += float(np.sum(omega*(n-previous)))
        previous = n
    return heat


def run():
    inp = json.loads((HERE/"inputs.json").read_bytes())
    old = json.loads((HERE/inp["parent_source"]).read_bytes())
    nx,ny = inp["base_shape"]
    length = inp["initial_link_spacing"]
    speed = inp["initial_speed_each_axis"]
    rho = inp["linear_stretch"]
    w = frequencies(nx,ny,speed,speed,length,length)
    scaled = frequencies(nx,ny,speed,speed,rho*length,rho*length)
    fixed_springs = frequencies(nx,ny,rho*speed,rho*speed,rho*length,rho*length)
    assert np.allclose(scaled, w/rho)
    assert np.allclose(fixed_springs,w)
    area = nx*ny*length**2
    coef = 3*ZETA3/(2*math.pi*speed**2)
    budget = 2*old["two_prepaid_children_return_banks"]
    batches = inp["matched_thermal_batches"]
    cutoff = inp["largest_mode_occupation_in_finite_bath"]
    qfactor = rho**(-1/batches)
    xmin = min(scaled)/max(inp["temperatures"])
    tail = math.exp(-(cutoff+1)*xmin)
    tail_error = 2*batches*len(w)*max(w)*(cutoff+1)*tail/(1-tail)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    cases = []
    for temp in inp["temperatures"]:
        s0,c0,u0 = thermo(w,temp)
        s1,c1,u1 = thermo(scaled,temp)
        change = temp*(s1-s0)
        finite_heat = finite_swap_heat(w, temp, rho, batches, cutoff)
        assert qfactor*change-tail_error <= finite_heat <= change+tail_error
        upper = math.log(rho)
        from_cap = temp*(upper/2)*sum(weight*thermo(w,temp*math.exp((1+node)*upper/2))[1]
                                       for node,weight in zip(nodes,weights))
        assert abs(change-from_cap) < 1e-9
        approx = coef*area*(rho*rho-1)*temp**3
        # Signed thermal work by the oscillations, with the static background and ZPE subtracted.
        work_by = change-(u1-u0)
        assert abs(work_by-((u0-temp*s0)-(u1-temp*s1))) < 1e-9
        assert abs(thermo(fixed_springs,temp)[0]-s0)<1e-9
        conditioned = float(Fraction(old["original_four_packet_trials"]["fixed_kinetic_offsets"]
                                     ["heldout_pi_over_three_split_and_two_ready"]))
        cases.append(dict(T=temp,initial_entropy=round(s0,8),final_entropy=round(s1,8),
                   initial_C=round(c0,8),final_C=round(c1,8),bath_heat_per_completed_stroke=round(change,8),
                   from_fixed_geometry_heat_capacity=round(from_cap,8),
                   acoustic_area_prediction_for_heat=round(approx,8),
                   acoustic_prediction_fractional_error=round(abs(approx/change-1),8),
                   thermal_work_by_modes=round(work_by,8),
                   finite_swap_heat=round(finite_heat,8),
                   heat_over_all_four_packet_usable_energy=round(change/budget,8),
                   full_root_mean_heat_pi_over_three_if_external_bath_supplied=round(conditioned*change,8)))
    ratio=cases[1]["bath_heat_per_completed_stroke"]/cases[0]["bath_heat_per_completed_stroke"]
    # Delta S = integral C(rho T) dlog(rho) is increasing with T. Enclose the
    # continuum/finite ratio everywhere between calibration nodes using endpoints.
    temperatures = np.geomspace(*inp["temperatures"], 129)
    changes = [thermo(scaled,t)[0]-thermo(w,t)[0] for t in temperatures]
    assert all(b>a for a,b in zip(changes,changes[1:]))
    amplitude = coef*area*(rho*rho-1)
    safe_lower = min(amplitude*t**2/d for t,d in zip(temperatures[:-1],changes[1:]))
    safe_upper = max(amplitude*t**2/d for t,d in zip(temperatures[1:],changes[:-1]))
    return {"finite_modes":len(w),"independent_area_increase":round(area*(rho*rho-1),8),
            "matched_batches":batches,"occupation_limit":cutoff,
            "uniform_finite_steps_relative_deficit_bound":round(1-qfactor,10),
            "uniform_heat_error_from_finite_occupation_bound":float(f"{tail_error:.5g}"),
            "thermal_history_initial_or_fresh_batch_tail_union_bound":float(f"{(batches+1)*len(w)*tail:.5g}"),
            "full_packet_budget_before_parent_and_children":budget,"cases":cases,
            "actual_heat_ratio_two_temperatures":round(ratio,7),
            "leading_acoustic_ratio":8,"constant_entropy_per_area_ratio_at_fixed_area_increment":2,
            "continuum_heat_over_finite_all_temperatures_lower_upper_outward_1e-6":
                [math.floor(safe_lower*1e6)/1e6, math.ceil(safe_upper*1e6)/1e6],
            "fixed_springs_reversible_heat_at_both_temperatures":0}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    dest=HERE/"results.json"
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        if dest.read_bytes()!=raw:
            raise ValueError("Finite acoustic or thermal audit changed")
    else:
        dest.write_bytes(raw)
    print("2117 finite acoustic area and heating",hashlib.sha256(raw).hexdigest()[:12])
