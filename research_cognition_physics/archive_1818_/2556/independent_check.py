"""A funded global phase check on a thermal interface and a one-bond counterexample."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def torus(lx, ly):
    return [(y*lx + x, yy*lx + xx)
            for y in range(ly) for x in range(lx)
            for xx, yy in (((x + 1) % lx, y), (x, (y + 1) % ly))]


def sweep_certificate(lx, ly, exhaustive=False):
    edges = torus(lx, ly)
    total = lx * ly
    count = 1 << total
    cuts = [sum(((state >> i) ^ (state >> j)) & 1 for i,j in edges)
            for state in range(count)]
    best = [0] * count
    parent = [0] * count
    for mask in range(1, count):
        prior = min((mask ^ (1 << i) for i in range(total) if mask & (1 << i)),
                    key=best.__getitem__)
        best[mask] = max(cuts[mask], best[prior])
        parent[mask] = prior
    mask = count-1
    rev = []
    while mask:
        prev = parent[mask]
        rev.append(mask ^ prev)
        mask = prev
    order = list(reversed(rev))
    bound = best[-1]
    if exhaustive:
        low = high = 0
        for state in range(count):
            pos, bank = state, bound
            for step in order:
                after = pos ^ step
                bank += cuts[pos]-cuts[after]
                assert 0 <= bank <= 2*bound and bank % 2 == 0
                low,high = min(low,bank-bound),max(high,bank-bound)
                pos = after
            assert bank == bound and pos == (count-1) ^ state
        assert low == -bound and high == bound
    return {"dimensions":[lx,ly],"monotone_sweep_cutwidth":bound,
            "order":[k.bit_length()-1 for k in order],
            "bank_levels_in_two_wall_units":bound+1}


def local_visibility_check():
    # Index is z. Pointer tag 0 or c|0> + sqrt(1-c^2)|1>, overlap c.
    rows = []
    for c in (1., .6, 0.):
        rho = [[.5, .5*c], [.5*c, .5]]
        xx = rho[0][1] + rho[1][0]
        bell = (sum(sum(row) for row in rho))/2
        distinguish = math.sqrt(1-c*c)
        assert abs(bell-(1+xx)/2)<1e-14
        rows.append({"upper_bond_tag_overlap":c,"marker_optimal_guess":(1+distinguish)/2,
                     "same_heat_branch_xx":xx,"conditional_bell":bell})
    return rows


def report():
    beta_epsilon = 0.55
    single_bit = 1/(1+math.exp(2*beta_epsilon))
    hot = single_bit**2
    return {"round":2556, "sweeps":[sweep_certificate(3,3,True),
                                     sweep_certificate(3,4,True),sweep_certificate(4,4)],
            "pointer_checks":local_visibility_check(),
            "single_fixed_nonreference_attempt":{"beta_epsilon":beta_epsilon,
                "thermal_bits":2,"each_bit_gap_in_wall_units":2,
                "two_bits_both_excited_probability":hot,
                "all_start_bell_at_zero_overlap":1-hot/2,
                "joint_hot_and_bell_return_at_zero_overlap":hot/2}}


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    path=ROOT/"independent_results.json"
    out=json.dumps(report(),sort_keys=True,indent=2)+"\n"
    if arg.parse_args().check:
        if out!=path.read_text(encoding="utf-8"): raise SystemExit("2556 independent drift")
    else:
        path.write_text(out,encoding="utf-8")
    print("2556 independent",hashlib.sha256(out.encode()).hexdigest()[:12])
