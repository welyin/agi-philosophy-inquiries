"""Loaded two-electron gate rail: finite equilibrium rectangle and a two-body alternative."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def run(cfg):
    spec = importlib.util.spec_from_file_location("seven_flux_sheet", HERE / cfg["sample_builder"])
    material = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(material)
    sample = material.Sample(cfg["flux"], read(cfg["sheet"]), read(cfg["pin"]))
    assert cfg["flux"] in read(cfg["reference_sector"])["total_flux_quanta"]
    _, _, bare = sample.matrices(*cfg["twists_rad"])
    def number(pos):
        return sample.occ[:, pos[0] + sample.nx * pos[1]]
    a = number(cfg["A"])
    rail = number(cfg["B"]) - a
    gates = {name: number(pos) for name, pos in cfg["remote_gate_sites"].items()}
    origin = bare + np.diag(sample.u*a)
    boltzmann_scale = material.HK * sample.v_hz
    force_unit = 6.62607015e-34*sample.v_hz/(cfg["length_nm"]*1e-9)*1e18
    u1, q1 = cfg["gate_step_V"], cfg["stroke_over_length"]

    def state(t, q, u, gate):
        levels, vec = np.linalg.eigh(origin+np.diag(q*rail+u*gates[gate]))
        inv_t = boltzmann_scale/t
        weights = np.exp(-inv_t*(levels-levels[0]))
        free = levels[0] - np.log(weights.sum())/inv_t
        weights /= weights.sum()
        diag = (abs(vec)**2)@weights
        return float(free), diag

    cold, hot = cfg["temperatures_K"]
    # Define the rival from cold C only. N*(N-1)/2 is one in the current sector.
    _, base = state(cold, 0, 0, "C")
    _, trained = state(cold, 0, u1, "C")
    cold_delta = trained - base
    cu = float(cold_delta@gates["C"])
    du = float(cold_delta@gates["D"])
    norm = math.hypot(cu, du)
    assert norm>1e-7
    rival = (cu*gates["D"]-du*gates["C"])/norm
    rival -= base@rival
    assert abs(base@rival) < 1e-12 and abs(trained@rival) < 1e-12
    out = {}
    for t in (cold, hot):
        for gate in gates:
            corners = {(q,u):state(t,q,u,gate) for q in (0,q1) for u in (0,u1)}
            delta = corners[0,u1][1] - corners[0,0][1]
            dens = float(delta@rail)
            load = -force_unit*dens
            extra = float(-force_unit*cfg["fixed_rival_strength"]*(delta@rival))
            mix = corners[q1,u1][0]-corners[q1,0][0]-corners[0,u1][0]+corners[0,0][0]
            trials={}
            for order in cfg["quadrature_orders"]:
                points,w = np.polynomial.legendre.leggauss(order)
                mech, elec = 0., 0.
                for node,weight in zip((1+points)/2,w/2):
                    q,u = node*q1, node*u1
                    s1 = state(t,q,u1,gate)[1]-state(t,q,0,gate)[1]
                    s2 = state(t,q1,u,gate)[1]-state(t,0,u,gate)[1]
                    mech += weight*q1*(s1@rail)
                    elec += weight*u1*(s2@gates[gate])
                trials[str(order)] = [float(mech),float(elec)]
            assert max(abs(x-mix) for x in trials[str(cfg["quadrature_orders"][-1])]) < 2e-9
            out[f"{t}_{gate}"] = {
                "charge_difference_change":dens,
                "physical_force_change_aN":load,
                "rival_force_change_aN":load+extra,
                "rival_minus_nominal_aN":extra,
                "finite_rectangle_free_energy_V":float(mix),
                "mechanical_electrical_integrals_V":trials,
                "mixed_work_over_h_MHz":float(mix*sample.v_hz/1e6)
            }
            end_delta = corners[q1,u1][1]-corners[q1,0][1]
            out[f"{t}_{gate}"]["force_change_at_end_aN"] = float(-force_unit*(end_delta@rail))
    # A positive zero-stroke force and negative average imply at least one internal zero.
    def force_difference(q, u):
        delta = state(cold,q,u,"D")[1]-state(cold,q,0,"D")[1]
        return float(-force_unit*(delta@rail))
    left, right = 0., q1
    assert force_difference(left,u1)>0 and force_difference(right,u1)<0
    for _ in range(28):
        mid = (left+right)/2
        if force_difference(mid,u1)>0:
            left=mid
        else:
            right=mid
    crossing_nm=(left+right)*cfg["length_nm"]/2
    # A rigorous Lipschitz buffer between grid nodes includes the full knob tolerance.
    # Kubo--Mori covariance is bounded by the product of the two spectral half ranges.
    tol=cfg["gate_and_position_scale_fractional_uncertainty_each"]
    def endpoint_box(q):
        knots=16
        ulist=np.linspace(u1*(1-tol),u1*(1+tol),knots+1)
        qlist=np.linspace(q*(1-tol),q*(1+tol),knots+1) if q else np.array([0.])
        lows=[]
        for x in qlist:
            base_prob=state(cold,x,0,"D")[1]
            for y in ulist:
                prob=state(cold,x,y,"D")[1]
                lows.append(-force_unit*float((prob-base_prob)@rail))
        inv_t=boltzmann_scale/cold
        slack=force_unit*inv_t*(2*q*tol/knots+0.5*u1*tol/knots)+1e-8
        return [min(lows)-slack,max(lows)+slack]
    robust = {str(int(q*cfg["length_nm"])):endpoint_box(q) for q in (0.,q1)}
    df_design = cfg["assumed_force_difference_halfwidth_aN"]
    assert robust["0"][0] > df_design and robust["6"][1] < -df_design
    train = out[f"{cold}_C"]
    dtrain = abs(train["charge_difference_change"])
    dc, df = cfg["assumed_density_difference_halfwidth"], cfg["assumed_force_difference_halfwidth_aN"]
    ftrain = abs(train["physical_force_change_aN"])
    assert ftrain > df and dtrain > dc
    lo, hi = (ftrain-df)/(dtrain+dc), (ftrain+df)/(dtrain-dc)
    for row in out.values():
        d = row["charge_difference_change"]
        limits = [-s*y for s in (lo, hi) for y in (d-dc,d+dc)]
        row["from_cold_C_inferred_aN_bounds"]=[min(limits),max(limits)]
        # Disjointness when an independent rival reading lands anywhere in its design interval.
        alt=row["rival_force_change_aN"]
        row["rival_and_training_prediction_disjoint"] = bool(alt+df<min(limits) or alt-df>max(limits))
    return {
        "V_over_length_aN":force_unit,
        "site_range_over_whole_cold_C_normalization":[cu/norm, -du/norm],
        "cold_C_inferred_force_unit_aN_interval":[lo,hi],
        "cold_D_internal_zero_nm_nominal":crossing_nm,
        "cold_D_start_end_force_bounds_aN_with_knob_tolerance":robust,
        "with_one_body_calibration_aN":out,
        "physical_measurement_made":False
    }


def agrees(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agrees(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(agrees(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=1e-7,abs_tol=5e-8)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(read("inputs.json"))
    if args.check:
        assert agrees(result,read("results.json"))
        print("3789 loaded forces, independent finite differences and two-electron rival reproduced")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
