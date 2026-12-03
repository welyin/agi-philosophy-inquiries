"""Two fresh time-labelled matter inputs, a single edge and two sealed references."""
import argparse
import cmath
from collections import defaultdict
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def norm2(state):
    return sum(abs(v)**2 for v in state.values())


def project_pairs(state, d, pairs):
    remaining = [i for i in range(6) if not any(i in pair for pair in pairs)]
    out = defaultdict(complex)
    for key, value in state.items():
        if all(key[a] == key[b] for a,b in pairs):
            out[tuple(key[i] for i in remaining)] += value/d**(len(pairs)/2)
    return norm2(out)


def receipts(pop, theta=0., flatten=False):
    d = len(pop)
    # Fresh locally neutral pairs c-RA, head-RB and spare-Re are independent.
    # First arrival a and tail share the conjugate/defining pairing.
    # Contracting c with the tail in the same pairing forces c=a, with weight pop[a].
    out = defaultdict(complex)
    for a,b,e in itertools.product(range(d), repeat=3):
        weight = math.sqrt(pop[a])/d**1.5
        weight *= (min(pop)/pop[a]) if flatten else 1.
        weight *= math.sqrt(pop[a])
        out[a,a,b,b,e,e] += weight*math.cos(theta)
        out[a,a,e,b,b,e] -= 1j*weight*math.sin(theta)
    s = norm2(out)
    return {"startup_success":s, "both_Bell_given_s":project_pairs(out,d,[(0,1),(2,3)])/s,
            "A_Bell_given_s":project_pairs(out,d,[(0,1)])/s,
            "B_Bell_given_s":project_pairs(out,d,[(2,3)])/s,
            "parked_B_Bell_given_s":project_pairs(out,d,[(4,3)])/s}


def exchange(unitary_angle):
    a=unitary_angle
    return [[math.cos(a),-cmath.exp(.31j)*math.sin(a)],
            [cmath.exp(-.31j)*math.sin(a),math.cos(a)]]


def check_static():
    d=2
    w=exchange(.73)
    v=[[w[j][i].conjugate() for j in range(2)] for i in range(2)]
    def prob(left,right):
        out=defaultdict(complex)
        for ia,ib,oa,ob in itertools.product(range(d),repeat=4):
            out[oa,ia,ob,ib,0,0]=left[oa][ib]*right[ob][ia]/d
        return project_pairs(out,d,[(0,1),(2,3)])/norm2(out)
    sat=prob(v,w)
    assert math.isclose(sat,1/d**2)
    filtered=prob([[.8,0],[0,.2]],[[.3,0],[0,1.]])
    assert filtered < sat
    return {"reciprocal_unitary_conditional_double_Bell":sat,
            "local_loss_example_double_Bell":filtered}


def run():
    result = {}
    for d in (2,3,5,6):
        p=[1/d]*d
        clean=receipts(p)
        assert math.isclose(clean["startup_success"],1/d**2)
        assert math.isclose(clean["both_Bell_given_s"],1)
        w=(d*d-1)/d**4
        result[str(d)]={"s":clean["startup_success"],"score_static_bound_subtracted":w,
                        "minimum_quantum_memory_dimension":d**2,
                        "one_sided_5pct_starts_if_ideal_score_observed":math.ceil(math.log(20)/(2*w*w))}
    pop=[1/11]*3+[4/11]*2
    mixed=receipts(pop)
    fixed=receipts(pop,flatten=True)
    assert math.isclose(mixed["startup_success"],7/121)
    assert math.isclose(mixed["both_Bell_given_s"],121/175)
    assert math.isclose(fixed["startup_success"],1/121)
    assert math.isclose(fixed["both_Bell_given_s"],1)
    head=[]
    for angle in [0,math.pi/6,math.pi/4,math.pi/2]:
        r=receipts([.5,.5],angle)
        assert math.isclose(r["B_Bell_given_s"],math.cos(angle)**2+math.sin(angle)**2/4)
        assert math.isclose(r["B_Bell_given_s"]+r["parked_B_Bell_given_s"],1.25)
        assert math.isclose(r["A_Bell_given_s"],1) and math.isclose(r["startup_success"],.25)
        head.append(r)
    return {"equal_single_block":result,"static_doublet_controls":check_static(),
            "nonuniform_five_actual_analyzer":{"probabilities":[str(Fraction(1,11))]*3+
                [str(Fraction(4,11))]*2,"unfiltered":mixed,"filtered":fixed,
                "unfiltered_certified_dimension":math.ceil(25*121/175)},
            "doublet_head_partial_swap_theta_pi_units":[0,1/6,1/4,1/2],
            "doublet_head_partial_swap":head}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,list):
        return [rounded(x) for x in v]
    return float(f"{v:.12g}") if isinstance(v,float) else v


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    obj=json.dumps(rounded(run()),sort_keys=True,ensure_ascii=False,indent=2)+"\n"
    dest=HERE/"independent_results.json"
    if args.check:
        if dest.read_text(encoding="utf-8-sig") != obj:
            raise SystemExit("2626 independent numerical mismatch")
    else:
        dest.write_bytes(obj.encode())
    print("2626 independent",hashlib.sha256(obj.encode()).hexdigest()[:12])
