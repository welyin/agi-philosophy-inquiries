"""Close the three-level material accounts and compare steady-clock statistics."""
import argparse
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_bytes())


def load(path):
    return runpy.run_path(str(HERE / path))


def significant(number):
    return format(number, ".13g") if number else "0"


def packing(i, j, swap):
    # After conversion the tuple is (low pump, high excitation bit, extra store).
    def common_repay(v):
        for head in (0, 1):
            v = swap(v, (0,2), (head,1), (head+1,0))
        return v

    def absorb(v):
        return swap(v, (1,2), (1,0), (0,j))

    def finish_repay(v):
        if i == 2:
            for k in (1, 2):
                v = swap(v, (0,2), (1,k), (2,k-1))
        return v
    steps = [common_repay, absorb, finish_repay]
    states = list(product(range(3), range(2), range(3)))
    for step in steps:
        for word in states:
            after = step(word)
            assert after in states and step(after) == word
            assert after[0] + j*after[1] + after[2] == word[0] + j*word[1] + word[2]
    return steps


def material(cfg):
    prior = load(cfg["tree_source"])
    pair = prior["block"](prior["prepared_leaf_pairs"](1)[0], 1)
    born = np.linalg.norm(pair)**2
    np.testing.assert_allclose(born, 3/8)
    bell = np.kron(pair,pair)/born
    route = load(cfg["sector_channel"])["verify_route"]
    hardware = load(cfg["converter"])
    old_data = read(cfg["thermal_spectra_and_meter"])
    setups = {}
    for name, prob in cfg["right_symmetric_given_low_sym_antisym"].items():
        mat = [[F(value),1-F(value)] for value in prob]
        out = route(np.asarray(mat, dtype=float), bell)
        table = { (2-r,2-c): [F(2,3),F(1,3)][r]*mat[r][c]
                  for r,c in product(range(2),repeat=2) }
        np.testing.assert_allclose(out["full_chosen_source_joint"],
            [[float(table[(i,j)]) for j in (2,1)] for i in (2,1)])
        hist = dict.fromkeys((-1,0,1),F(0))
        for (i,j),probability in table.items():
            # Check the physical operation even on a sector with zero probability.
            low,high,carrier,pump,work = hardware["trial"](i,j,True)
            assert (low,high,carrier,pump,work) == (0,1,0,2-i,1+i-j)
            sequence = packing(i,j,hardware["swap"])
            start = pump,high,1
            state = start
            for step in sequence:
                state = step(state)
            assert state == (2,0,1+j-i) and work+state[2]==2
            for step in reversed(sequence):
                state = step(state)
            assert state == start
            hist[work-1] += probability
        reference = old_data["conditional_instruments"][name]["protocols"]["converted"]
        nonzero = {str(k):str(v) for k,v in hist.items() if v}
        assert nonzero == reference["work_change"]
        setups[name] = hist
    return setups


def compute(cfg):
    histograms = material(cfg)
    old_clock = read(cfg["old_clock"])
    setup = read(cfg["old_static"])
    static = setup["new_static_fixture"]
    r1,r2,ref,mid = (D(str(setup["radii"][key])) for key in
                        ("inner","outer","reference","midpoint_clock"))
    base = D(str(static["inner_proper_mass_length_base"]))
    total = D(str(static["total_ADM_mass_length"]))
    conversion = D(str(static["geometry_length_per_KG_energy"]))
    gap = D(str(old_clock["static"]["one_grid_energy_KG"]))
    k_cal = D(str(old_clock["static"]["K"]))
    w = (k_cal-1)*gap
    step = conversion*w
    solve = load(cfg["old_shell_code"])["solve_static"]
    ratio = r1/r2

    def state(x):
        mu=base+x*step
        mass=mu-mu**2/(2*r1)
        def f(m,r):
            return 1-2*m/r
        old=solve(float(mu),float(total),float(r1),float(r2),float(ref),
                  {"inner":float(r1),"middle":float(mid),"shell":float(r2)})
        ns=old["clock_sq"]
        clock=(f(mass,r1)/f(mass,r2)).sqrt()
        middle=(f(mass,mid)/f(mass,r2)).sqrt()
        outer=r2*(f(mass,r2).sqrt()-f(total,r2).sqrt())
        np.testing.assert_allclose([float(clock),float(middle),float(outer)],
                [np.sqrt(ns["inner"]/ns["shell"]),np.sqrt(ns["middle"]/ns["shell"]),
                 old["outer"]["proper"]], rtol=1e-12)
        u=1-mu/r1
        assert abs(clock - u/(1-ratio+ratio*u*u).sqrt()) < D("1e-55")
        assert abs(1-middle**2-(1-clock**2)/2)<D("1e-55")
        return clock, outer, middle
    points={x:state(x) for x in (-1,0,1)}
    g={x:row[0] for x,row in points.items()}
    slope=(g[1]-g[-1])/2
    curvature=(g[1]+g[-1])/2-g[0]
    assert curvature < 0 and slope < 0
    # Uniformly bound the small second difference by analytic endpoint extrema.
    umin=1-(base+step)/r1
    umax=1-(base-step)/r1
    def coefficient(u,norm_u):
        den=1-ratio+ratio*norm_u**2
        return step**2/2*3*ratio*(1-ratio)*u/(r1**2*den**2*den.sqrt())
    assert coefficient(umin,umax) <= -curvature <= coefficient(umax,umin)

    def geometry_stats(hist):
        weights={x:D(v.numerator)/D(v.denominator) for x,v in hist.items()}
        signed=sum(x*p for x,p in weights.items())
        wrong=sum(x*x*p for x,p in weights.items())
        shifts=[sum((g[s*x]-g[0])*p for x,p in weights.items()) for s in (1,-1)]
        absolute=sum(sum(abs(g[s*x]-g[0])*p for x,p in weights.items())
                     for s in (1,-1))/2
        assert abs((shifts[0]+shifts[1])/2-curvature*wrong)<D("1e-55")
        assert abs((shifts[0]-shifts[1])/2-slope*signed)<D("1e-55")
        assert abs(absolute-abs(slope)*wrong)<D("1e-55")
        return [significant(z) for z in (*shifts,absolute)]
    for x in (-1,0,1):
        geometry_stats({y:F(int(y==x)) for y in (-1,0,1)})
    ready=read(cfg["old_max_initial_cell"])["j4_and_two_roots_per_attempt"]
    return {
        "born_two_roots_before_additional_acceptance":"9/64",
        "joint_old_Gibbs_cell4_and_both_sources_if_unchanged":ready,
        "all_packing_gates_basis_and_inverse_cases":4*18*3,
        "work_gap_in_old_KG_units":significant(w),
        "one_local_cell_geometrical_mass_length":significant(step),
        "inner_outer_clock_ratio_zero":significant(g[0]),
        "A_odd_response":significant(slope),
        "B_even_mean_response":significant(curvature),
        "lower_upper_verified_abs_B_by_concavity":[
            significant(coefficient(umin,umax)),significant(coefficient(umax,umin))],
        "row_with_key_d_inner_clock_shift_outer_trim_and_middle_squared_shift":{
            str(x):[significant(g[x]-g[0]),
                    significant(points[x][1]-points[0][1]+x*step),
                    significant(points[x][2]**2-points[0][2]**2)] for x in (-1,0,1)},
        "mean_W_inside_shift_mean_Z_inside_shift_and_sym_mean_absolute":{
            name:geometry_stats(hist) for name,hist in histograms.items()},
        "half_separation_budget_for_routed_average_clock_shift":significant(-curvature/3),
        "half_separation_budget_for_routed_mean_absolute_clock_shift":significant(-slope/3),
        "heldout_middle_over_inner_squared_clock_shift":"1/2",
        "coincident_complete_pockets_invariant_per_trial":True}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    with localcontext() as ctx:
        ctx.prec=72
        result=compute(read("inputs.json"))
    data=(json.dumps(result,indent=2)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("2016 clock or returned stocks changed")
    else:
        path.write_bytes(data)
    print("2016",hashlib.sha256(data).hexdigest()[:12])
