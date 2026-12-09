"""Finite charged ring and a magnetomechanical load in two geometric control protocols."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def geometry(k, r, lock):
    z = r * math.sqrt(abs(k))
    if k == 0:
        return 2*math.pi*r, math.pi*r*r
    if lock == "circumference":
        assert k*r*r < 1  # smaller cap, before the equator
        return 2*math.pi*r, 2*math.pi*r*r / (1+math.sqrt(1-k*r*r))
    arc = math.sin if k>0 else math.sinh
    return 2*math.pi*r*arc(z)/z, math.pi*r*r*(arc(z/2)/(z/2))**2


def trace_ring(n, j, phi, t):
    momentum = (2*math.pi*np.arange(n)+phi)/n
    levels = -2*j*np.cos(momentum)
    f = -t*np.logaddexp.reduce(-levels/t)
    p = np.exp((f-levels)/t)
    energy = float(p @ levels)
    return dict(free=float(f), energy=energy,
                phase_slope=float(p @ (2*j*np.sin(momentum)/n)),
                hopping_slope=energy/j)


def work(cfg,k,lock,t,r=None):
    radius = cfg["reference_radius"] if r is None else r
    length, area = geometry(k,radius,lock)
    l0 = 2*math.pi*cfg["reference_radius"]
    b = cfg["flat_phase"]/(cfg["charge_over_hbar"]*math.pi*cfg["reference_radius"]**2)
    j = cfg["reference_hopping"]*math.exp(-cfg["length_elasticity"]*(length/l0-1))
    phi = cfg["charge_over_hbar"]*b*area
    loaded = trace_ring(cfg["sites"],j,phi,t)
    zero = trace_ring(cfg["sites"],j,0,t)
    w = loaded["free"] - zero["free"]
    u = loaded["energy"] - zero["energy"]
    fid = cfg["fiducial_radius"]
    fid_length, _ = geometry(k,fid,"radius")
    stiffness = cfg["spring_stiffness"]*(1+cfg["lever_gain"]*(1-fid_length/(2*math.pi*fid)))
    assert stiffness > 0
    magnetic = (cfg["moment_coupling"]*b)**2/2
    aux_fixed = -magnetic/cfg["spring_stiffness"]
    aux_connected = -magnetic/stiffness
    return dict(ring_work=w, heat_to_ring=u-w, ring_energy_change=u,
                dW_dphi=loaded["phase_slope"], final_current_in_phase_units=-loaded["phase_slope"],
                dW_dJ=loaded["hopping_slope"]-zero["hopping_slope"],
                phi=phi, hopping=j, area=area, perimeter=length, stiffness=stiffness,
                fixed_total_work=w+aux_fixed, connected_total_work=w+aux_connected,
                connected_minus_fixed=aux_connected-aux_fixed)


def solve(cfg):
    data = {}
    r = cfg["reference_radius"]
    phi = cfg["flat_phase"]
    lgrad = -cfg["length_elasticity"]*cfg["reference_hopping"]
    for t in cfg["temperatures"]:
        cases = {str(k):{lock:work(cfg,k,lock,t) for lock in ("circumference","radius")}
                 for k in cfg["curvatures"]}
        flat = cases["0"]["radius"]
        spacing = 1e-5
        changes = {}
        for label in ("ring_work","connected_total_work","fixed_total_work","heat_to_ring"):
            slopes = {}
            for lock in ("circumference","radius"):
                slopes[lock]=(work(cfg,spacing,lock,t)[label]-work(cfg,-spacing,lock,t)[label])/(2*spacing)
            radial = (work(cfg,0,"radius",t,r+spacing)[label]-work(cfg,0,"radius",t,r-spacing)[label])/(2*spacing)
            prediction = r**3*radial/6
            assert abs(slopes["circumference"]-slopes["radius"]-prediction)<3e-10
            changes[label]=dict(**slopes, predicted_difference_from_flat_radius=prediction)
        from_ports = r**2*(phi*flat["dW_dphi"]/3 + lgrad*flat["dW_dJ"]/6)
        assert abs(from_ports-changes["ring_work"]["predicted_difference_from_flat_radius"])<3e-10
        data[str(t)]=dict(cases=cases, curvature_slopes=changes,
                           predicted_from_flat_flux_and_tension=from_ports)
    bound_j=max(c["hopping"] for v in data.values() for case in v["cases"].values() for c in case.values())
    dj=cfg["max_hopping_calibration_error"]
    # Free energy is 1-Lipschitz in Hamiltonian operator norm.
    # Each endpoint also tolerates an independent phase setting error, including nominal zero.
    halfwidth=(4*dj+4*(bound_j+dj)*cfg["max_loop_phase_error"]/cfg["sites"]
        + 2*math.log(cfg["sites"])*cfg["max_bath_temperature_error"]
        +cfg["auxiliary_work_calibration_error_each"]+cfg["error_each_flux_work_meter"]
        +cfg["other_work_bias_per_sweep"])
    for temp in data.values():
        for k in cfg["curvatures"]:
            if k:
                case=temp["cases"][str(k)]
                assert abs(case["radius"]["connected_minus_fixed"])>2*halfwidth
                assert abs(case["radius"]["ring_work"]-case["circumference"]["ring_work"])>2*halfwidth
    return dict(temperatures=data, work_halfwidth_one_sweep=halfwidth)


def check(actual,ref):
    if isinstance(actual,dict):
        assert actual.keys()==ref.keys()
        for key in actual:
            check(actual[key],ref[key])
    else:
        assert math.isclose(actual,ref,rel_tol=5e-7,abs_tol=2e-10),(actual,ref)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=solve(json.loads((HERE/"inputs.json").read_bytes()))
    if args.write:
        with (HERE/"results.json").open("x",encoding="utf8") as f:
            json.dump(values,f,indent=2)
            f.write("\n")
    else:
        check(values,json.loads((HERE/"results.json").read_bytes()))
        print("2982 geometric work and heat protocols, flat response transfer and curvature load verified.")
