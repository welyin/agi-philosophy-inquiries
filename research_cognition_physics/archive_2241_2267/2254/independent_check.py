"""Exact 2x5x5 source with product two-station marginals and four balanced routes."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent


def norm(weights):
    total = sum(weights)
    return [w/total for w in weights]


def marginal(table, indices):
    values = {}
    for address, probability in table.items():
        key = tuple(address[i] for i in indices)
        values[key] = values.get(key, F(0)) + probability
    return values


def run():
    data = json.loads((HERE/"inputs.json").read_bytes())
    clock = json.loads((HERE.parent/"../archive_2198_2240/2236"/"results.json").read_bytes())
    hi, lo = map(int, data["conserved_child_energy_high_low"])
    pattern = data["route_order_energy_and_charge_at_A"]
    rates = [F(str(x)) for x in data["swap_probabilities"]]
    last_flag = F(str(data["fourth_route_zero_energy_flag_ready_probability"]))
    assert pattern == [[1,1],[1,-1],[-1,1],[-1,-1]]
    labels = [(hi if sign == 1 else lo, z) for sign, z in pattern]
    parent_r, left_r, right_r = F(4,5), F(41,50), F(39,50)
    gamma = F(51,50)
    p = norm([1, parent_r**(hi+lo)])
    # Paired delivery modes occupy the same index in these two local alphabets.
    a = norm([F(1)] + [left_r**e * gamma**z for e,z in labels])
    b = norm([F(1)] + [right_r**(hi+lo-e) * (1/gamma)**(-z) for e,z in labels])
    keys = list(itertools.product(range(2), range(5), range(5)))
    prod = {(i,j,k): p[i]*a[j]*b[k] for i,j,k in keys}
    forward = prod[1,0,0]
    diag = [prod[0,i,i]-forward for i in range(1,5)]
    delta = {}
    for i,j,k in keys:
        if not j or not k:
            x = F(0)
        elif j==k:
            x = diag[j-1]
        else:
            x = -(diag[j-1]+diag[k-1])/2+sum(diag)/6
        delta[i,j,k] = x if i==1 else -x
    correlated = {k:prod[k]+delta[k] for k in keys}
    assert min(correlated.values()) > 0 and sum(correlated.values()) == 1
    for indices in itertools.combinations(range(3), 2):
        assert marginal(prod,indices) == marginal(correlated,indices)
    parent = marginal(correlated,[0])
    children = marginal(correlated,[1,2])
    shuffled = {(i,j,k):parent[i,]*children[j,k] for i,j,k in keys}
    assert shuffled == prod
    # All allowed amplitudes along this particular prearranged perturbation.
    scale_lo = max(-prod[k]/x for k,x in delta.items() if x > 0)
    scale_hi = min(-prod[k]/x for k,x in delta.items() if x < 0)
    rows = []
    for r, ((energy,charge), gate) in enumerate(zip(labels,rates),1):
        flag = last_flag if r==4 else F(1)
        assert correlated[1,0,0] == correlated[0,r,r]
        plus = gate*flag*shuffled[1,0,0]
        minus = gate*flag*shuffled[0,r,r]
        dnet = plus-minus
        given_jump = plus/(plus+minus)
        # Distribution-free bound for +/-1 full-trial current after shuffling, under iid trials.
        successes = math.ceil(math.log(40)/(2*(float(given_jump)-0.5)**2))
        rows.append(dict(left_energy=energy,left_charge=charge,common_gate=float(gate),
                         ready_factor=float(flag),correlated_each_full_rate=float(gate*flag*forward),
                         shuffle_forward_rate=float(plus),shuffle_reverse_rate=float(minus),
                         shuffle_ratio=float(plus/minus),shuffle_net_full=float(dnet),
                         conditional_forward_given_jump=float(given_jump),
                         accepted_jumps_hoeffding_one_sided_1_in_40=successes))
    assert len({1 if row["shuffle_net_full"]>0 else -1 for row in rows}) == 2
    frac = clock["spatial_transfer"]["geodetic_fraction"]
    return dict(local_labels_A=labels,
                local_labels_B=[(hi+lo-e,-z) for e,z in labels],
                redshifted_inverse_temperatures=[-math.log(float(x)) for x in [parent_r,left_r,right_r]],
                electrochemical_offsets=[math.log(float(gamma)),-math.log(float(gamma))],
                parent_forward_before_gate=float(forward),
                min_complete_state_probability=float(min(correlated.values())),
                min_complete_state_address=list(min(correlated,key=correlated.get)),
                perturbation_scales_allowed=[float(scale_lo),float(scale_hi)],
                equal_pair_marginal_entries=[10,10,25], readings=rows,
                example_tolman_clock_fraction_from_2236=frac,
                clock_only_log_odds_scale_for_unit_betaE=frac,
                common_source_copy_swaps_leave_distribution_unchanged=True)


def normalized(x):
    if isinstance(x,float):
        return round(x,12) if abs(x)>1e-10 else float(f"{x:.11g}")
    if isinstance(x,dict):
        return {k:normalized(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return [normalized(v) for v in x]
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    encoded=(json.dumps(normalized(run()),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=encoded:
            raise SystemExit("2254 independent result differs")
    else:
        path.write_bytes(encoded)
    print("2254 independent",hashlib.sha256(encoded).hexdigest()[:12])

