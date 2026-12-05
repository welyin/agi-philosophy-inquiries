"""Extremal charging and birth-return probabilities with a finite calibrated heat supply."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sector_counts(n, cost, p):
    peak, both, tail = 0., 0., 0.
    for k in range(n+1):
        d = math.comb(n,k)
        sub = math.comb(n,k-cost) if k >= cost else 0
        per_word = p**k*(1-p)**(n-k)
        peak += per_word*min(d,2*sub)
        both += per_word*min(d,sub)
        if k <= n-cost:
            tail += per_word*d
    assert both <= (p/(1-p))**cost*tail + 1e-11
    return peak,both


def explicit_matching(n, cost):
    """Build a closed-basis permutation, then advance and reverse each input word."""
    incoming = [(1,w,0) for w in range(2**n)]
    by_weight = [[w for w in range(2**n) if w.bit_count()==k] for k in range(n+1)]
    moved = {}
    for k in range(cost,n+1):
        targets = [(ell,w,1) for ell in (1,0) for w in by_weight[k-cost]]
        for source, destination in zip(by_weight[k],targets):
            initial = (1,source,0)
            moved[initial] = destination
            moved[destination] = initial
    assert len(set(moved.values()))==len(moved)
    rows=[]
    for initial in incoming:
        ell,word,raised = moved.get(initial,initial)
        assert word.bit_count()+cost*raised == initial[1].bit_count()
        assert moved.get((ell,word,raised),(ell,word,raised))==initial
        rows.append((initial[1].bit_count(),raised,ell))
    return rows


def calculate():
    source = json.loads((HERE.parent/"../archive_1855_1892/1865"/"results.json").read_bytes())
    p = source["retuned"]["populations_before_after"][0]
    delta = source["static"]["one_grid_energy_KG"]
    ratio = p/(1-p)
    out = {}
    for n,cost in [(4,1),(8,2),(12,3),(64,4),(256,16),(512,17),(512,18)]:
        prob,joint = sector_counts(n,cost,p)
        if n<=12:
            parsed=explicit_matching(n,cost)
            direct=sum(p**k*(1-p)**(n-k)*step for k,step,_ in parsed)
            good=sum(p**k*(1-p)**(n-k)*step*ell for k,step,ell in parsed)
            undone=sum(p**k*(1-p)**(n-k)*ell for k,_,ell in parsed)
            assert max(abs(direct-prob),abs(good-joint),abs(undone-(1-prob+joint)))<1e-10
        out[f"{n}_cells_{cost}_gaps"] = {"raise":round(prob,10),"raise_and_reverse_births":round(joint,10),
            "reverse_ready_at_max_raise":round(1-prob+joint,10),"asymptotic_raise":round(min(1,2*ratio**cost),10)}
    return {"p":p,"delta":delta,"reliable_single_bit_work_threshold_in_cell_gaps":round(math.log(2)/(-math.log(ratio)),9),
            "finite_probabilities":out}


if __name__ == "__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check",action="store_true")
    data=calculate()
    wire=json.dumps(data,indent=2)+"\n"
    path=HERE/"independent_results.json"
    if arg.parse_args().check:
        assert json.loads(path.read_bytes())==data
    else:
        path.write_text(wire,encoding="utf8")
    print("1956 independent",hashlib.sha256(wire.encode()).hexdigest()[:12])
