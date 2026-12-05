"""Same-daughter two-authority transaction following the original public heat read."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_old(cfg):
    path = HERE / cfg["prior_check"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg["prior_check_sha256"]
    spec = importlib.util.spec_from_file_location("old_two_readers", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    return old, old.load_source(json.loads((HERE / cfg["prior_cfg"]).read_bytes()))


def theatre(old, paid, cfg, n):
    """Conditional on one ready h, retain two root populations and unnormalised Bell joint."""
    ptr = old.vectors(cfg["e"], cfg["d"], cfg["d"])
    g = float(ptr[0] @ ptr[1])
    u = 3/8
    sin_angle = (1-2*u)*math.sqrt(3)/(2*g*math.sqrt(u*(1-u)))
    ph = np.exp(-1j*math.asin(sin_angle))
    M = np.array([[math.sqrt(1-u),-ph*math.sqrt(u)],[math.sqrt(u),ph*math.sqrt(1-u)]])
    table = {}
    for h in (0,3):
        sign, U = paid.histories(h,[0,n,0])
        rows = M if sign == 1 else M.conj() @ np.diag([1.,-1.])
        wave = np.einsum("ot,tr,ty->ory", rows, U, ptr)
        for end in (0,1):
            a,b = wave[end]
            cross = a*b.conj()
            # The existing feedback sees only the old terminal result; no page-dependent refit.
            correction = np.exp(-1j*np.angle(cross.sum()))
            for y in range(4):
                probabilities = np.abs(wave[end,:,y])**2
                bell = (probabilities.sum()+2*(cross[y]*correction).real)/4
                table[sign,end,y] = np.array([*probabilities,bell])
        total = sum(val for (s,_,_),val in table.items() if s == sign)
        loss = .75*(1-g*g)
        old_f = (1+math.sqrt(u*(u-(1-u)*loss))+math.sqrt((1-u)*(1-u-u*loss)))/2
        np.testing.assert_allclose(total,[1,1,old_f],atol=6e-11,rtol=0)
    return table


def move(state, role, op, backward, model, cap):
    """Physical two-level exchange on a pole or the work/rotor pair."""
    levels = model.TREE.LEVEL
    pay, emit = model.TREE.PAY[role], model.TREE.EMIT[role]
    j,w,r,m = state
    if op.startswith("pay"):
        before,after = (levels["A_parent"],levels["B_parent"]) if role else (
            levels["A_daughter"],levels["B_daughter"])
        if backward:
            before,after = after,before
        assert m == before
        new_j = j + (-1 if backward else 1)*model.TREE.KICKS[role]
        new_w = w + ((pay if backward else -pay) + j*j-new_j*new_j)
        result = (new_j,new_w,r,after)
    else:
        before,after = (levels["B_parent"],levels["B_daughter"]) if role else (
            levels["A_parent"],levels["A_daughter"])
        if backward:
            before,after = after,before
        assert m == before
        result = (j,w,r+(-emit if backward else emit),after)
    jj,ww,rr,mm = result
    if not(0 <= ww <= cap and 0 <= rr <= model.TOP):
        return None
    assert j*j+w+r+m == jj*jj+ww+rr+mm
    return result


def round_trip(state, direction, model, cap=20, switches=(True, True), trace=None):
    """First contact is reversed, second forward. Roll back EVERY completed microstep on refusal."""
    first = int(direction == 1)
    steps = [(first,op,True) for op in reversed(model.THERM["routes"][str(first)])]
    steps += [(1-first,op,False) for op in model.THERM["routes"][str(1-first)]]
    current = state
    walked = []
    for index,(role,op,backward) in enumerate(steps):
        enabled = switches[index//2]
        nxt = move(current,role,op,backward,model,cap) if enabled else None
        if nxt is None:
            for old,r,o,b in reversed(walked):
                current = move(current,r,o,not b,model,cap)
                assert current == old
                if trace is not None:
                    trace.append(current)
            assert current == state
            return False, state
        walked.append((current,role,op,backward))
        current = nxt
        if trace is not None:
            trace.append(current)
    j,w,r,m = state
    expected_j = j+3*direction
    assert current == (expected_j,w+2*direction+j*j-expected_j**2,r-2*direction,m)
    return True,current


def start(n,r,sign,end,topup=0):
    j = 1-end
    return j,n-9+end*(1-3*sign)+topup,r+14,7


def physical_filter(n,r,sign,end,dirn):
    return ((n >= (22 if end == 0 else 18 if sign == 1 else 12)) if dirn == 1
            else r <= 16 and n >= (14 if end == 0 else 22 if sign == 1 else 16))


def display(v):
    p = float((v[0]+v[1])/2)
    return dict(root0=v[0],root1=v[1],success=p,success_and_old_Bell=v[2],
                old_Bell_given_success=v[2]/p if p else None)


def count(table, n, r, direction, y, hot):
    good = np.zeros(3)
    for sign,weight in ((1,1-hot),(-1,hot)):
        for end in (0,1):
            if physical_filter(n,r,sign,end,direction):
                good += weight*table[sign,end,y]
    return good


def calculate(cfg):
    old, paid = load_old(cfg)
    H = paid.H
    hot = float(H.RATIO**3/(1+H.RATIO**3))
    table = theatre(old,paid,cfg,11)
    w = H.gibbs(H.THERM["work_top"],H.RATIO)
    rad = H.gibbs(H.TOP,H.RATIO)
    active = sum(rad[:H.ACTIVE])
    ready = float(sum(w[11:])*sum(rad[:19])*active/6)
    conditional = {}
    all_source = {}
    for direction,key in ((1,"forward"),(-1,"reverse")):
        total = np.zeros(3)
        gated_ready = 0.
        counts = set()
        for n in range(11,21):
            local = theatre(old,paid,cfg,n)
            for t,values in local.items():
                np.testing.assert_allclose(values,table[t],atol=2e-13)
            for r in range(19):
                for sign in (1,-1):
                    for end in (0,1):
                        state = start(n,r,sign,end)
                        valid,after = round_trip(state,direction,H)
                        assert valid == physical_filter(n,r,sign,end,direction)
                        if valid:
                            ok,restored = round_trip(after,-direction,H)
                            assert ok and restored == state
                            counts.update((state[0],after[0]))
                choice = float(w[n]*rad[r]*active/6)
                total += choice * count(table,n,r,direction,3,hot)
                gated_ready += choice
        assert np.isclose(gated_ready,ready)
        all_source[key] = display(total)
        assert all(-3 <= j <= 3 for j in counts)
        conditional[key] = {str(n):display(count(table,n,cfg["fixed_r"],direction,3,hot))
                            for n in cfg["fixed_work"]}
    splits = {f"{sign},{end},{y:02b}":display(v) for (sign,end,y),v in table.items()}
    vetoes = {f"{y:02b}":display(count(table,14,0,1,y,hot)) for y in range(4)}
    # y denotes the pair admitted after independently inverting the two switches.
    copied = theatre(old,paid,dict(cfg,d=0.),14)
    copied_vetoes = {f"{y:02b}":display(count(copied,14,0,1,y,hot)) for y in range(4)}
    assert copied_vetoes["01"]["success"] == copied_vetoes["10"]["success"] == 0
    assert copied_vetoes["11"]["success"] > 0
    deposit = np.zeros(3)
    for sign,weight in ((1,1-hot),(-1,hot)):
        for end in (0,1):
            deposit += weight*table[sign,end,3]
    for n in range(11,21):
        for r in range(19):
            for shift in range(21):
                initial = [start(n,r,sign,end,shift) for sign,end in ((1,0),(1,1),(-1,1))]
                if all(0<=s[1]<=20 for s in initial):
                    assert not all(round_trip(s,1,H)[0] for s in initial)
            assert all(round_trip(start(n,r,sign,end,22-n),1,H,cap=21)[0]
                       for sign,end in ((1,0),(1,1),(-1,1)))
    example = start(14,0,-1,1)
    local_traces = {}
    for first in (False,True):
        for second in (False,True):
            record = [example]
            valid, final = round_trip(example,1,H,switches=(first,second),trace=record)
            assert valid == (first and second)
            assert valid or final == example
            local_traces[f"{int(first)}{int(second)}"] = record
    assert local_traces["10"][2] == (1,13,6,10)
    for sign,end in ((1,0),(1,1),(-1,1)):
        assert round_trip(start(14,0,sign,end,4 if end else 8),1,H)[0]
    return dict(round=2308,prior_active_source_fraction=ready,model_realization_observed=False,
        perfectly_copied_report_switch_challenge=copied_vetoes,
        old_mid_double_yes_all_shells=display(deposit),old_final_joint_by_shell= splits,
        stock_given_original_ready=conditional,signed_source_rates=all_source,
        single_and_double_local_toggle_at_n14_forward=vetoes,
        local_physical_challenges_at_stock14=local_traces,
        root_filter_only_Bell_ceiling_at_stock14=(.5+math.sqrt(vetoes["11"]["root0"]*
            vetoes["11"]["root1"])/(vetoes["11"]["root0"]+vetoes["11"]["root1"])),
        stock14_central_two_stage_example=dict(before=list(start(14,0,-1,1)),
            after=list(round_trip(start(14,0,-1,1),1,H)[1])),
        uniform_extra_credit=dict(required_effective_initial_N=22,maximum_from_negative_heat_headroom=21,
            sufficient_new_top=21,additional_max_j=4),
        old_unconditional_Bell_inside_ready=0.8186975709)


def rounded(item):
    if isinstance(item,dict):
        return {k:rounded(v) for k,v in item.items()}
    if isinstance(item,(list,tuple)):
        return [rounded(v) for v in item]
    if isinstance(item,(float,np.floating)):
        return round(float(item),11)
    return item


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    payload=(json.dumps(rounded(calculate(json.loads((HERE/"inputs.json").read_bytes()))),
                        indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    target=HERE/"results.json"
    if args.check:
        if target.read_bytes()!=payload:
            raise SystemExit("results mismatch")
    else:
        target.write_bytes(payload)
    print("2308",hashlib.sha256(payload).hexdigest()[:12])
