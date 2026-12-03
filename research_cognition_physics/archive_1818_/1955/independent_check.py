"""Two-basis Choi test at the actual addressed outgoing pairs (standard library)."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def bits(index, count):
    return tuple((index >> shift) & 1 for shift in reversed(range(count)))


def hadamard(state):
    return [
        sum((-1)**((i & j).bit_count())*amp
            for j,amp in enumerate(state))/math.sqrt(len(state))
        for i in range(len(state))
    ]


def four_wire_choi(swap_addresses):
    # Physical output order is reference g, reference s, D, R'. The input S
    # is reset to a fixed ready state in both cases; ideal fusion also succeeds.
    out = [0.] * 16
    for g in (0,1):
        for s in (0,1):
            d, r = g, g^s
            if swap_addresses:
                d, r = r, d
            out[8*g+4*s+2*d+r] += .5
    return out


def score(state, basis):
    measured = state if basis=="Z" else hadamard(state)
    probability = 0.
    for index,amplitude in enumerate(measured):
        a,b,d,r = bits(index,4)
        correct = (a==d and b==d^r) if basis=="Z" else (a==d^r and b==r)
        if correct:
            probability += abs(amplitude)**2
    return probability


def encode(g_state,s_state,swapped):
    out = [0.] * 4
    for g in (0,1):
        for s in (0,1):
            d,r = g,g^s
            if swapped:
                d,r = r,d
            out[2*d+r] += g_state[g]*s_state[s]
    return out


def dot(a,b):
    return sum(x.conjugate()*y for x,y in zip(a,b))


def compute():
    ideal = four_wire_choi(False)
    crossed = four_wire_choi(True)
    out = {}
    for name,state in (("correct",ideal),("crossed_whole_pairs",crossed)):
        out[name] = {"Z_pass":score(state,"Z"),"X_pass":score(state,"X"),
                     "joint_process_fidelity":abs(dot(ideal,state))**2}
    plus = [1/math.sqrt(2),1/math.sqrt(2)]
    minus = [plus[0],-plus[1]]
    arbitrary = [.6,.8j]
    assert abs(dot(encode(plus,arbitrary,True),encode(plus,arbitrary,False))-1)<1e-13
    assert abs(dot(encode(arbitrary,[1,0],True),encode(arbitrary,[1,0],False))-1)<1e-13
    target = encode(minus,plus,False)
    challenger = encode(minus,plus,True)
    # X_ell is a flip of the R' orientation with D unchanged.
    def probability_x_positive(state):
        return (1+sum(a.conjugate()*state[i^1] for i,a in enumerate(state)).real)/2
    out["withheld_minus_ancestor_plus_payload"] = {
        "correct_Xell_plus":probability_x_positive(target),
        "crossed_Xell_plus":probability_x_positive(challenger)}
    # Verify the intersection of the two physical frame checks by tracing the
    # product of their projectors. Both rank four at mid-output, product rank one.
    z_indices = [i for i in range(16) if score([int(i==k) for k in range(16)],"Z")>.9]
    x_indices = [i for i in range(16) if score(hadamard([int(i==k) for k in range(16)]),"X")>.9]
    overlap = sum(abs(((-1)**((i&j).bit_count()))/4)**2 for i in z_indices for j in x_indices)
    assert abs(overlap-1)<1e-13
    n = 24000
    epsilon = 1-math.exp(math.log(.05)/n)
    delta = 2*epsilon
    out["zero_failures_example_not_measurement"] = {
        "randomized_trials":n,"one_sided_confidence":.95,"mean_failure_upper":epsilon,
        "Choi_infidelity_upper":delta,"worst_case_half_diamond_upper":
            math.sqrt(8*delta/(1+math.sqrt(1-delta)))}
    out["static_energy_costs_units"] = {"forward_births_paid":7,"independent_pair_fusions_return":6,
                                       "two_neutral_outputs_rest_energy":2}
    return out


def tidy(obj):
    if isinstance(obj,dict):
        return {key:tidy(value) for key,value in obj.items()}
    if isinstance(obj,float):
        return 0. if abs(obj)<1e-13 else round(obj,12)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = tidy(compute())
    path = Path(__file__).with_name("independent_results.json")
    encoded = json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.check:
        if result != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("stored results differ")
    else:
        path.write_text(encoded,encoding="utf-8")
    print(hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12])
