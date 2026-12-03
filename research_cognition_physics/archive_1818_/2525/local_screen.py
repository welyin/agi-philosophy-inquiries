"""Herald one or more GHZ addresses using only local energy-band flags and inventory."""
import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path
from stock_readout import rates

HERE = Path(__file__).resolve().parent
INITIAL, FLIPPED = (1,1,1,1),(0,2,2,0)


def no_intersection(size, good):
    # Inclusion-exclusion; recurrence avoids large factorial quotients.
    term = total = Fraction(1)
    for j in range(min(good)):
        term *= -Fraction(math.prod(v-j for v in good), (j+1)*(size-j)**3)
        total += term
    assert 0 <= total <= 1
    return total


def all_same_herald(rows,k):
    size = sum(rows[0])
    compatible = [row[a]+row[b] for row,a,b in zip(rows,INITIAL,FLIPPED)]
    if min(compatible)<k:
        return Fraction(0)
    no_more = no_intersection(size-k, [n-k for n in compatible])
    ways = Fraction(0)
    for word in (INITIAL,FLIPPED):
        if any(row[v]<k for row,v in zip(rows,word)):
            continue
        ways += math.prod(Fraction(math.comb(row[v],k),math.comb(size,k)) for row,v in zip(rows,word))
    return math.comb(size,k)*ways*no_more


def toy_test():
    row = (1,2,1)
    perms = list(set(itertools.permutations([0,1,1,2])))
    counts = Counter()
    for tracks in itertools.product(perms,repeat=4):
        candidates = [w for w in zip(*tracks)
                      if all(v in (a,b) for v,a,b in zip(w,INITIAL,FLIPPED))]
        if candidates and all(w==candidates[0] for w in candidates) and candidates[0] in (INITIAL,FLIPPED):
            counts[len(candidates)] += 1
    for k in range(1,4):
        assert Fraction(counts[k],len(perms)**4) == all_same_herald([row]*4,k)
    return dict(sorted(counts.items()))


def joint_fidelity(k):
    old = json.loads((HERE.parent/"2524/results.json").read_text(encoding="utf8"))["multiple_reflection_bound"]
    # Published rounded coefficients are widened before applying the uniform bound.
    layer = old["per_slab_transfer_norm_error"]+1e-10
    angle = math.sqrt(2*(old["phase_error_allowance"]+1e-11))/2
    u = math.expm1(k*math.log1p(layer))
    eps2 = (u+k*angle)**2 + u**2
    return max(0,1-eps2/2)**2


def report():
    warm,cold = (604,302,151),(1024,32,1)
    result = {}
    for label, rows in [("original",(warm,cold,cold,warm)),("switched",(cold,warm,warm,cold))]:
        result[label] = {
            str(k): {"all_launch_herald_probability":float(f"{float(all_same_herald(rows,k)):.10g}"),
                     "one_flight_joint_GHZ_fidelity_lower":round(joint_fidelity(k),10)}
            for k in (1,2,3,4)}
    result["switched_accept_with_measured_active_background"] = rates(joint_fidelity)
    joint = joint_fidelity(2)
    pass_lower = 0.5-math.sqrt(1-joint)
    result["original_two_selected_to_equal_energy_logical_GHZ"] = {
        "pass_given_two_lower":round(pass_lower,10),
        "per_stock_probability_lower":round(pass_lower*float(all_same_herald([warm,cold,cold,warm],2)),12),
        "conditional_logical_fidelity_lower":round(1-(1-joint)/pass_lower,10),
    }
    result["toy_counts_out_of_20736"] = {str(k):v for k,v in toy_test().items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    data = json.dumps(report(),indent=2)+"\n"
    path = HERE/"local_screen_results.json"
    if check:
        assert path.read_text(encoding="utf8") == data
        print("2525 local screen",hashlib.sha256(data.encode()).hexdigest()[:12])
    else:
        path.write_bytes(data.encode())
