"""Pair U(3) characteristic classes and reconstruct conditional oriented history receipts."""
import argparse
import cmath
from fractions import Fraction as F
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
TAU = 2*math.pi


def read(name):
    return json.loads((HERE/name).read_bytes())


def residue(K, m):
    return F(2*K, 3)-m


def winding(chern):
    # Entries 12,13,14,23,24,34. The oriented intersection form is hyperbolic.
    a, b, c, d, e, f = chern
    return a*f-b*e+c*d


def interval_error(z, w):
    return abs(cmath.phase(z*w.conjugate()))


def run():
    cfg = read("inputs.json")
    sheet = read(cfg["sheet"])
    heat = read(cfg["raw_heat"])
    n = cfg["sheet_flux_xy"]
    assert sheet["orders_to_allowed_flux_at_receipts"]["6"]==[n]
    assert sheet["uniform_branch"]["signed_index"]==n
    angles = cfg["source_angles_rad"]
    theta = angles["color"]
    theta_em = angles["unit_charge_em"]
    histories = cfg["histories"]
    ref = histories["reference"]
    assert (ref["K"],ref["m"])==(0,0)
    angle_tol = cfg["phase_calibration_error_rad"]
    p_tol = cfg["absolute_error_per_probability"]
    budget = cfg["per_calibrator_phase_budget_rad"]
    unit = {}
    records = {}
    for name, h in histories.items():
        K, m = h["K"], h["m"]
        assert winding([n,0,0,0,0,K])==K
        Qc = residue(K, m)
        ch = cmath.exp(1j*(theta*float(Qc)+theta_em*K))
        indices = [Qc+F(K,3), Qc+F(4*K,3), F(K)]
        assert all(q.denominator==1 for q in indices)
        if name=="reference":
            assert ch==1
            continue
        visibility, offset = h["visibility"], h["calibrated_offset_rad"]
        raw = ch*cmath.exp(1j*offset)
        px, py = (1+visibility*raw.real)/2, (1+visibility*raw.imag)/2
        decoded = complex(2*px-1, 2*py-1)*cmath.exp(-1j*offset)
        unit[name] = decoded/abs(decoded)
        phase_uncertainty = angle_tol+math.asin(2*math.sqrt(2)*p_tol/visibility)
        assert interval_error(ch, unit[name])<1e-14 and phase_uncertainty<budget
        records[name] = dict(K=K, c2=m, Qc=str(Qc), index_d_u_e=[int(q) for q in indices],
                             ideal_raw_probabilities=[px,py], decoded_phase_rad=cmath.phase(unit[name]),
                             per_readout_phase_bound_rad=phase_uncertainty)
    blind = unit["A"]**2*unit["B"].conjugate()
    assert interval_error(blind,unit["holdout"])<1e-14
    # Necessary on A and B, hence sufficient on the full integer lattice.
    periods = [(a, F(b)-F(2*a,3)) for a,b in itertools.product(range(-3,4),repeat=2)]
    for K,m in itertools.product(range(-3,4),repeat=2):
        roots = [(-1,m-K), (0,-m), (0,0)]
        assert tuple(-sum(axis) for axis in zip(*roots))==(1,K)
        assert sum(a*d+b*c for (a,b),(c,d) in itertools.combinations(roots,2))==m
        color_roots = [(a+F(1,3),b+F(K,3)) for a,b in roots]
        assert sum(a*b for a,b in color_roots)==residue(K,m)
        for a,b in periods:
            assert (a*residue(K,m)+b*K).denominator==1
    assert (residue(1,0)).denominator==3
    assert winding([1,2,3,4,5,6])==8
    # A single mixed receipt permits a continuous change in the color angle.
    delta = 0.31
    assert abs(cmath.exp(1j*((theta+delta)*2/3+theta_em-2*delta/3))-unit["B"])<1.e-14
    old_theta = cfg["nuisance_example"]["angles_rad"]
    slope = cfg["nuisance_example"]["slope_e_cm"]
    edm = read(cfg["strong_port"])
    cancel = [-slope*t for t in old_theta]
    assert all(abs(x)<=edm["other_edm_abs_e_cm_upper"] for x in cancel)
    assert all(slope*t+x==0. for t,x in zip(old_theta,cancel))
    old_static = dict(flux=n, energy_uniform_over_Estar=1,
                      colored_topological_phase_rad=0, electromagnetic_topological_phase_rad=0,
                      coarse_thermal_rows=heat["thermal_rows"],
                      uniform_transverse_spectrum=sheet["uniform_branch"],
                      nonuniform_example=sheet["three_cell_nonuniform_witness"],
                      old_EDM_compensators_e_cm=cancel)
    return dict(static_same_in_both_branches=old_static,
                exact_period_checks=len(periods)*49, phase_calibration=records,
                holdout_prediction_rad=cmath.phase(blind),
                holdout_prediction_radius_rad=3*budget,
                holdout_prediction_vs_readout_radius_rad=4*budget)


def same(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    if isinstance(x,str):
        return x==y
    return math.isclose(x,y,rel_tol=2.e-12,abs_tol=1.e-44)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.write:
        with (HERE/"results.json").open("x",encoding="utf8") as stream:
            stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if args.check or not args.write:
        assert same(result,read("results.json"))
    print("Held-out angle:",result["holdout_prediction_rad"])
