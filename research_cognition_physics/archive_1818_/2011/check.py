"""Compare a material address transfer with an independently covariant finite link."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())


def equal(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-11)


def tidy(x):
    if isinstance(x, dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    if isinstance(x, F):
        return str(x)
    if isinstance(x, (np.floating, float)):
        return round(float(x),12) or 0.0
    return x


def actual_samples():
    old = runpy.run_path(str(HERE/CFG["original_pair_source"]))
    samples = []
    for s in (0,1):
        raw, _, _ = old["prepared_leaf_pairs"](s)
        pair = old["block"](raw,1)
        equal(np.linalg.norm(pair)**2,3/8)
        eq = pair/np.linalg.norm(pair)
        equal(eq@eq.conj().T,np.eye(3)/3)
        samples.append(eq)
    # Keep the two local shadows through low-station filtering.
    pair2 = np.kron(*samples)
    swap = np.eye(9).reshape(3,3,9).swapaxes(0,1).reshape(9,9)
    plus,minus = (np.eye(9)+swap)/2,(np.eye(9)-swap)/2
    screened = plus @ pair2
    equal(np.linalg.norm(screened)**2,2/3)
    screened /= np.linalg.norm(screened)
    equal(screened @ screened.conj().T, plus/6)
    return screened,minus


def generators():
    out = []
    for i,j in itertools.combinations(range(3),2):
        sym = np.zeros((3,3),complex)
        sym[i,j] = sym[j,i] = 1
        alt = np.zeros((3,3),complex)
        alt[i,j],alt[j,i] = -1j,1j
        out.extend((sym,alt))
    return out+[np.diag([1,-1,0]),np.diag([1,1,-2])]


def link_and_tests(screened,minus):
    I = np.eye(3)
    singlet = I.flatten()/math.sqrt(3)
    # Output factors: left edge colour, right edge anticolour, right packet.
    W = np.kron(I,singlet[:,None])
    equal(W.conj().T @ W,I)
    for x in generators():
        equal(np.kron(x,np.eye(9)) @ W,W @ x)
        right = np.kron(I, np.kron(-x.T,I) + np.kron(I,x))
        equal(right @ W,0)
    # Transition plus its adjoint swaps the working input and dressed output;
    # the output orthogonal complement is stationary. Works on unknown partners.
    P = W @ W.conj().T
    U = np.block([[np.zeros((3,3)), W.conj().T],[W, np.eye(27)-P]])
    equal(U@U,np.eye(30))
    # Two full isometries, including all old partners and both links.
    both = np.kron(W,W)
    moved = both @ screened
    # Order after transpose: H1,H2, left/right link 1, left/right link 2, shadows.
    high = moved.reshape(3,3,3,3,3,3,9).transpose(2,5,0,1,3,4,6).reshape(9,-1)
    rh = high @ high.conj().T
    equal(rh,np.eye(9)/9)
    equal(both.conj().T @ moved,screened)
    p0 = np.trace(minus @ (screened @ screened.conj().T)).real
    p1 = np.trace(minus @ rh).real
    equal(p0,0)
    equal(p1,1/3)
    # Optional compatible abelian energies: unchanged initial energy equals final
    # high-energy clock + field increment + coloured edge cost + new battery.
    energy_cases = 0
    for n in (-1,0,1):
        for j,d in itertools.product(range(5),CFG["vacuum_to_active_energy_in_ladder_cells"]):
            after = j-(n+2)-d
            if 0 <= after <= 4:
                assert n*n+4*j == (n+2)**2+4*(1+d+after)
                energy_cases += 1
    return {"active_edge_dimension":9,"edge_including_distinct_vacuum":10,
            "full_extended_swap_dimension":30,"tested_all_eight_generators_each_end":True,
            "balanced_energy_pairs_checked":energy_cases,
            "conditional_antisym_address":p0,"conditional_antisym_independent":p1}


def orient_comparison(screened,minus):
    X = np.roll(np.eye(3),1,axis=0)
    Z = np.diag(np.exp(2j*np.pi*np.arange(3)/3))
    items = [np.linalg.matrix_power(X,i)@np.linalg.matrix_power(Z,j)
             for i,j in itertools.product(range(3),repeat=2)]
    for i,j in itertools.product(range(3),repeat=2):
        E = np.outer(np.eye(3)[i],np.eye(3)[j])
        equal(sum(w@E@w.conj().T for w in items)/9,(i==j)*np.eye(3)/3)
    all_cases = []
    same = []
    for i,A in enumerate(items):
        for j,B in enumerate(items):
            x = np.kron(A,B) @ screened
            p = np.linalg.norm(minus @ x)**2
            equal(p,(9-abs(np.trace(A.conj().T @ B))**2)/24)
            all_cases.append(p)
            if i==j:
                same.append(p)
    return {"finite_direction_programs":9,"same_mean":sum(same)/len(same),
            "independent_mean":sum(all_cases)/len(all_cases),"max_relative_case":max(all_cases)}


def rates(r, M):
    Z = sum(r**j for j in range(M+1))
    out = {}
    for d in CFG["vacuum_to_active_energy_in_ladder_cells"]:
        p = sum((r**j for j in range(2+d,M+1)),start=r*0)/Z
        ready = F(3,8)**2*F(2,3)
        success = ready*p*p
        signal = success/3
        n = (math.ceil(math.log(CFG["miss_probability_for_sequential_trials"])/math.log1p(-float(signal)))
             if signal else None)
        out[str(d)] = {"one_transfer":p,"pair_root_herald_and_local_sym_filter":ready,
                       "complete_double_root_and_both_arrive":success,
                       "unconditional_independent_link_antisym_click":signal,
                       "attempts_for_at_least_one_click_with_95pct_chance":n}
    return out


def run():
    old = runpy.run_path(str(HERE/CFG["charged_scan"]))
    old_cfg = json.loads((HERE/CFG["charged_scan_inputs"]).read_bytes())
    result = old["calculate"](old_cfg)
    assert result["accepted_initial_ladder_levels"] == [2,3,4]
    screened, minus = actual_samples()
    K = json.loads((HERE/CFG["static_clock"]).read_bytes())["static_clock_ratio"]
    M = json.loads((HERE/CFG["old_ladder"]).read_bytes())["battery_top"]
    actual = rates(3**(1-K),M)
    equal(actual["0"]["one_transfer"],result["static_fixture"]["packet_transferred"])
    return tidy({"dimension_and_transport":link_and_tests(screened,minus),
                 "shared_program_counterexample":orient_comparison(screened,minus),
                 "inherited_clock_ratio":K,"old_five_level_battery":actual,
                 "separate_exact_ratio_1_3":rates(F(CFG["didactic_lower_temperature_ratio"]),M),
                 "both_transfers_already_heralded_95pct_attempts":8})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    body = json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    path = HERE/"results.json"
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("Stored finite-link result changed")
    else:
        path.write_text(body,encoding="utf8")
    print("2011",hashlib.sha256(body.encode()).hexdigest()[:12])
