"""Two local heat payments hidden behind the same complete boundary-sector record."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
from itertools import product
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
PROGRAM = "MBMBM"
GEOMETRY = (0, 0, 1, 1, 0, 0)


def material_events(i, j, gate, hot):
    """Resolve the actual input energy and the independently sampled bright sector."""
    business = gate == "M"
    old, neighbour = (i, j) if business else (j, i)
    bright = (F(1,8) if business else F(2,5)) if old else F(1)
    for incoming, weight in enumerate((1-hot[neighbour], hot[neighbour])):
        if incoming == old:
            yield i, j, 0, 0, weight
            continue
        delta = 1-2*old
        # Payments are a pair of coefficients (gap, J); both basic gaps are equal.
        yield (1-i if business else i), (j if business else 1-j), delta, delta*neighbour, weight*bright
        if bright!=1:
            yield i, j, 0, 0, weight*(1-bright)


def enumerate_histories(hot):
    # Keep all choices and all heat payments until the final public selection.
    states = {((0,), (0,), (0,0), (0,0)):F(1)}
    for gate in PROGRAM:
        children = defaultdict(F)
        for (ii,jj,mb,bb),prob in states.items():
            for i,j,base,cross,weight in material_events(ii[-1], jj[-1],gate,hot):
                m,b = mb,bb
                if gate=="M":
                    m=(mb[0]+base, mb[1]+cross)
                else:
                    b=(bb[0]+base, bb[1]+cross)
                children[ii+(i,),jj+(j,),m,b] += prob*weight
        states=children
    assert sum(states.values())==1
    accepted=defaultdict(F)
    for (ii,jj,m,b),prob in states.items():
        assert m[0]+b[0]==ii[-1]+jj[-1] and m[1]+b[1]==ii[-1]*jj[-1]
        if jj==GEOMETRY and ii[-1]==0:
            a,c=ii[1],ii[3]
            assert b==(0,a-c) and m==(0,c-a)
            accepted[a,c]+=prob
    return accepted


def analytic(hot):
    def matter(old,new,shell):
        flip = hot[shell] if not old else (1-hot[shell])/8
        return flip if old!=new else 1-flip
    return {(a,b):matter(0,a,0)*hot[a]*matter(a,b,1)*(1-hot[b])*F(2,5)*matter(b,0,0)
            for a,b in product(range(2),repeat=2)}


def both_signs_sample_size(p):
    # Conditional on independent ready trials and error-free thermal signs.
    log_one = math.log1p(-float(p))
    log_two = math.log1p(-2*float(p))
    def coverage(n):
        return 1-2*math.exp(n*log_one)+math.exp(n*log_two)
    left,right=0,1
    while coverage(right)<.95:
        right*=2
    while right-left>1:
        mid=(left+right)//2
        if coverage(mid)<.95:
            left=mid
        else:
            right=mid
    assert coverage(right-1)<.95<=coverage(right)
    return right


def shortest_common_record():
    counts={}
    witnesses=[]
    for length in range(1,6):
        count=0
        for order in product("MB",repeat=length):
            groups=defaultdict(set)
            for changes in product((0,1),repeat=length):
                i,j,paid=0,0,0
                trajectory=[j]
                for gate,change in zip(order,changes):
                    if gate=="M":
                        i ^= change
                    else:
                        next_j=j^change
                        paid+=i*(next_j-j)
                        j=next_j
                    trajectory.append(j)
                if (i,j)==(0,0):
                    groups[tuple(trajectory)].add(paid)
            for trajectory, amounts in groups.items():
                if min(amounts)<0<max(amounts):
                    count+=1
                    witnesses.append(("".join(order),trajectory))
        counts[str(length)]=count
    assert witnesses==[(PROGRAM,GEOMETRY)]
    return counts


def analysis(hot):
    event=enumerate_histories(hot)
    assert event==analytic(hot) and event[0,1]==event[1,0]
    ready=sum(event.values())
    post={pair:weight/ready for pair,weight in event.items()}
    one_side=post[1,0]
    estimates={}
    residual=F(0)
    for a in (0,1):
        mu=sum(p*(a-b) for (a0,b),p in post.items() if a0==a)/sum(
            p for (a0,b),p in post.items() if a0==a)
        estimates[str(a)]=str(mu)
        residual+=sum(p*(a-b-mu)**2 for (a0,b),p in post.items() if a0==a)
    return {
        "conditional_path_law_a_b":{str(a)+str(b):str(post[a,b]) for a,b in sorted(post)},
        "raw_path_weights_fixed_start_and_clock":{str(a)+str(b):str(event[a,b]) for a,b in sorted(event)},
        "ideal_end_sector_and_geometry":str(ready), "recoil_and_geometry":str(ready*F(8,9)),
        "square_error_in_J_squared":str(2*one_side),
        "exact_classification_probability_at_nonzero_J":str(1-2*one_side),
        "one_extra_upward_bath_label_conditional_means_in_J":estimates,
        "one_extra_upward_bath_label_square_error_in_J_squared":str(residual),
    }


def calculate():
    inputs=json.loads((HERE.parent/"2065/inputs.json").read_bytes())
    odds=[F(*inputs[key]) for key in ("base_material_hot_odds","shifted_material_hot_odds")]
    assert odds==[F(2,5),F(1,5)] and F(*inputs["base_boundary_hot_odds"])==odds[0]
    recoil=json.loads((HERE.parent/"2059/results.json").read_bytes())["conditional_rows"][-1]["channels"]
    assert abs(recoil["singlet"][2]-8/9)<1e-10 and recoil["octet"][2]==0
    hot=[o/(1+o) for o in odds]
    summary=analysis(hot)
    recoil_accepted=F(summary["recoil_and_geometry"])
    one_sign=F(summary["raw_path_weights_fixed_start_and_clock"]["10"])*F(8,9)
    samples={}
    for name,scale in [("prepared_00_fixed_program",F(1)),("prepared_00_fair_clocks",F(1,32)),
                        ("gibbs_start_tested_and_fair_clocks",F(5,34*32))]:
        samples[name]={"prob_joint_accept":str(recoil_accepted*scale),
                       "prob_accept_and_prescribed_nonzero_sign":str(one_sign*scale),
                       "independent_ready_trials_for_95_percent_both_signs":both_signs_sample_size(one_sign*scale)}
    equal=enumerate_histories([hot[0]]*2)
    assert equal==analytic([hot[0]]*2)
    return {"nonzero_J":summary,"ready_trial_denominators":samples,
            "number_of_program_and_geometry_pairs_with_both_signs_by_length":shortest_common_record(),
            "matched_temperature_J_zero":{"ideal_end_sector_and_geometry":str(sum(equal.values())),
                                           "distinct_physical_boundary_net_heats":1,
                                           "boundary_net_heat_always":0}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calculate(),indent=2)+"\n").encode("utf-8")
    path=HERE/"independent_results.json"
    if args.check:
        if data!=path.read_bytes():
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(data)
    print("2066 resolved boundary heat",hashlib.sha256(data).hexdigest()[:12])
