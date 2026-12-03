"""Replay two real recoil transactions and a third, initially thermal energy ladder."""

import argparse
import cmath
from collections import defaultdict
from fractions import Fraction as F
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import cos, log, pi, sin
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def load(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TREE = load("recoil_2231", HERE/CFG["previous_transactions"])
SPIN = load("spin_2231", HERE/CFG["source_material"])
THERM = TREE.THERMAL
TOP = THERM["radiation_top"]
GAP = CFG["gap_steps"]
ACTIVE = (TOP+1)//(2*GAP)*(2*GAP)
RATIO = F(*THERM["gibbs_ratio_radiation"])
ANGLE = float(F(*CFG["calibration_angle_pi_units"]))*pi


def gibbs(top, ratio):
    weights = [ratio**n for n in range(top+1)]
    return [a/sum(weights) for a in weights]


def transaction(role, j, work, rad):
    mass = TREE.LEVEL["A_parent"]
    conserved = j*j + work + rad + mass
    for action in THERM["routes"][str(role)]:
        if action.startswith("pay"):
            new_j = j + TREE.KICKS[role]  # material is in the S23=+ sector
            new_work = work-TREE.PAY[role]-(new_j**2-j**2)
            if not 0 <= new_work <= THERM["work_top"]:
                return False, j, work, rad, mass
            j, work, mass = new_j, new_work, mass+TREE.PAY[role]
        else:
            if rad+TREE.EMIT[role] > TOP:
                return False, j, work, rad, mass
            rad, mass = rad+TREE.EMIT[role], mass-TREE.EMIT[role]
        assert conserved == j*j+work+rad+mass
    assert mass == TREE.LEVEL["B_daughter"]
    return True, j, work, rad, mass


def contact(j, h, phase):
    """Exact resonance-restricted two-rung rotations. h is actual ladder level."""
    if h < ACTIVE:
        lower = h % (2*GAP) < GAP
        if j == 2 and lower:
            new = (1, h+GAP)
        elif j == -1 and not lower:
            new = (-2, h-GAP)
        else:
            new = None
        if new:
            assert j*j+h == new[0]**2+new[1]
            factor = cmath.exp(1j*phase)
            return [(j,h,factor*cos(ANGLE)),(*new,-1j*factor*sin(ANGLE))]
    return [(j,h,1+0j)]


def audit(start, weights, phase=0):
    j0, n0, r0 = start
    count, finished = defaultdict(float), defaultdict(float)
    ends = defaultdict(set)
    hout = [0.]*(TOP+1)
    overlap = 0j
    for h, ph in enumerate(weights):
        if not ph:
            continue
        vectors = []
        for root in (0,1):
            first, second = TREE.word(1,root)
            ok, j, n, r, _ = transaction(first,j0,n0,r0)
            assert ok
            vec = {}
            for jc, hc, amp in contact(j,h,phase):
                done, jf, nf, rf, mass = transaction(second,jc,n,r)
                assert nf+rf+jf*jf+hc+mass+TREE.LEVEL["B_daughter"] == (
                    n0+r0+j0*j0+h+2*TREE.LEVEL["A_parent"])
                prob = float(ph)*abs(amp)**2/2
                heat = hc-h
                count[heat] += prob
                hout[hc] += prob
                ends[heat].add((jf,nf,rf,done))
                if done:
                    finished[heat] += prob
                    vec[jf,nf,rf,hc] = amp
            vectors.append(vec)
        overlap += float(ph)*sum(complex(v).conjugate()*vectors[0].get(k,0)
                                 for k,v in vectors[1].items())
    good = sum(finished.values())
    assert np.isclose(sum(count.values()),1) and np.isclose(sum(hout),1)
    return {
        "heat": dict(count),
        "all_heat": sum(q*p for q,p in count.items()),
        "completed_fraction": good,
        "completed_only_heat": sum(q*p for q,p in finished.items())/good,
        "raw_completed_Bell_joint": (good+overlap.real)/2,
        "best_global_phase_completed_Bell_joint": (good+abs(overlap))/2,
        "ends": {str(k): [list(t) for t in sorted(v)] for k,v in sorted(ends.items())},
        "out": hout
    }


def entropy(p):
    return -sum(x*log(x) for x in p if x)


def pretty(x):
    if isinstance(x,dict):
        return {k:pretty(v) for k,v in x.items()}
    if isinstance(x,list):
        return [pretty(v) for v in x]
    if isinstance(x,float):
        return round(x,10)
    return x


def run():
    source = json.loads((HERE/CFG["two_rotors"]).read_bytes())
    assert source["calibration_start_j_work_receiving"] == CFG["resource_limited_start_j_work_radiation"]
    code,(_,q23) = SPIN.material()
    pure = np.sqrt(3)*code @ (code.T @ np.eye(16)[:,6])
    assert np.allclose(q23@pure,pure) and np.isclose(np.linalg.norm(pure),1)
    assert (TREE.PAY,TREE.EMIT,TREE.KICKS) == ((3,5),(6,8),[2,-1])
    assert F(*CFG["reference_population_logical_high_first"]) == F(1,2)
    assert TOP==32 and ACTIVE==30 and GAP==3
    full = gibbs(TOP,RATIO)
    active_fraction = sum(full[:ACTIVE])
    active = [v/active_fraction if n<ACTIVE else F(0) for n,v in enumerate(full)]
    p = RATIO**GAP/(1+RATIO**GAP)
    ideal = CFG["all_histories_start_j_work_radiation"]
    base = audit(ideal,active)
    blocked = audit(CFG["resource_limited_start_j_work_radiation"],active)
    phase = pi*float(F(*CFG["alternate_resonant_phase_pi_units"]))
    altered = audit(ideal,active,phase)
    unconditional = audit(ideal,full)
    s = F(3,4)
    plus, minus = s*(1-p)/2, s*p/2
    correlated_recovery = []
    for both in (F(0), p):
        hot_in = s*(F(1,2)-both)
        hot_out = s*(p-both)
        assert hot_in-hot_out == plus-minus
        correlated_recovery.append(float(1-hot_in-hot_out))
    assert np.allclose([base["heat"][3],base["heat"][-3]], [float(plus),float(minus)])
    for label in ("heat","ends"):
        assert base[label] == altered[label]
    assert np.isclose(base["raw_completed_Bell_joint"],.75)
    assert np.isclose(altered["best_global_phase_completed_Bell_joint"],(1+.5*abs(1-2*float(p)))/2)
    assert np.isclose(blocked["completed_fraction"],float(1-plus))
    assert np.isclose(blocked["completed_only_heat"],float(-3*minus/(1-plus)))
    p_out = p + plus-minus
    pop = base.pop("out")
    altered.pop("out")
    blocked.pop("out")
    full_pop = unconditional.pop("out")
    old = np.asarray([float(x) for x in full])
    levels = np.arange(TOP+1)
    pi_block = [0,2,4,1,3,5]  # original level -> assigned lower-energy position
    extracted = sum(pop[n]*(n%6-pi_block[n%6]) for n in range(ACTIVE))
    max_full = np.dot(levels, full_pop) - np.dot(levels, sorted(full_pop,reverse=True))
    assert np.isclose(max_full, float(active_fraction)*extracted)
    assert np.isclose(np.dot(levels,full_pop-old),unconditional["all_heat"])
    assert np.all(np.diff(old)<=0)
    gain_one = (p_out-(1-p_out)*RATIO**2)/(1+RATIO+RATIO**2)
    first_inversion = (RATIO**2/(1+RATIO**2)-p)/(F(1,2)-p)
    active_heat = 3*(plus-minus)
    raw_w = gibbs(THERM["work_top"],F(*THERM["gibbs_ratio_work"]))
    all_prep = F(1,3)*F(1,2)*sum(raw_w[11:])*sum(full[:TOP-14+1])
    dS = entropy(full_pop)-entropy(old)
    beta = -log(float(RATIO))
    divergence = sum(f*log(f/i) for f,i in zip(full_pop,old) if f)
    assert np.isclose(beta*unconditional["all_heat"]-dS,divergence)
    return pretty({
        "thermal_active_probability":float(active_fraction),"old_hot_within_group":float(p),
        "new_hot_within_group":float(p_out),"active":base,"old_n9":blocked,
        "same_energy_tables_resonant_phase_pi_over_two":altered,
        "full_33_thermal_receiver":unconditional,
        "work_from_active_adjacent_inversion":float(gain_one),
        "final_P3_over_P2":float(p_out/((1-p_out)*RATIO**2)),
        "minimum_exchange_probability_to_invert_P3_over_P2":float(first_inversion),
        "maximum_active_cyclic_mean_work":float(extracted),
        "maximum_full_cyclic_mean_work":float(max_full),
        "fraction_of_received_heat_cyclically_extractable":extracted/float(active_heat),
        "initial_to_final_full_entropy_change_in_kB":dS,"full_relative_entropy_to_initial":divergence,
        "angular_transfer_to_first_rotor_during_contact_in_hbar_active":-float(plus+minus),
        "probability_of_unit_mechanical_work_on_ready_active_trials":float(1-plus-minus),
        "mechanical_recovery_range_with_same_diagonal_marginals_and_mean_heat":correlated_recovery,
        "energy_of_one_bit_work_output_above_passive_at_unseen_success":float(1-2*(plus+minus)),
        "source_fraction_old_independent_stock_and_half_j0_with_material":float(all_prep),
        "source_fraction_also_challenging_active_heat_levels":float(all_prep*active_fraction),
        "max_TV_for_inversion_witness_positive_active":float(gain_one/2)
    })


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=json.dumps(run(),indent=2,ensure_ascii=False)+"\n"
    target=HERE/"results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=result:
            raise SystemExit("2231 result mismatch")
    else:
        target.write_bytes(result.encode("utf-8"))
    print("2231 verified",hashlib.sha256(result.encode("utf-8")).hexdigest()[:12])
