"""Fixed harmonic programs, physical refunded sources, and joint Bell readout."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction as F
from math import comb, pi, sqrt
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
OLD = runpy.run_path(str(HERE.parent/"2180"/"check.py"))


def harmonics(count, a, b):
    """Subnormalized squared amplitudes for zero receipt histories."""
    return [comb(count,j)*a**(count-j)*b**j for j in range(count+1)]


def success_blocks(weights, k):
    return [min(weights[off:off+k+1]) for off in range(len(weights)-k)]


def check_collective(weights, k):
    blocks = success_blocks(weights, k)
    # For each classical input ket x and program irrep j, at most one tag.
    for x, j in itertools.product(range(2**k), range(len(weights))):
        w = x.bit_count()
        amplitudes_squared = [v/weights[j] if j == off+w and weights[j] else F(0)
                              for off, v in enumerate(blocks)]
        assert sum(amplitudes_squared) <= 1
    # Choi map for two genuine independent inputs retains every off-diagonal.
    # The norm is subnormalized because the earlier history is part of inputs.
    for z in (1+0j, 1j, -1+0j, -1j, (3+4j)/5):
        for off, v in enumerate(blocks):
            for x in range(2**k):
                w = x.bit_count()
                j = off+w
                actual = (sqrt(v/weights[j])*sqrt(weights[j])*z**j
                          if weights[j] else 0)
                assert abs(actual-sqrt(v)*z**off*z**w) < 2e-12
    return sum(blocks, F(0))


def thermal(m, k, n):
    hot = F(INPUT["p"])
    transfer = F(INPUT["transfer_given_hot"])
    a = 1-hot
    b = hot*(1-transfer)**n
    paid = 1-a-b
    per_history = {}
    for zero in range(m+1):
        weights = harmonics(zero,a,b)
        history_weight = comb(m,zero)*paid**(m-zero)
        per_history[m-zero] = history_weight*check_collective(weights,k)
    equalized = 2*min(a,b)
    eligible = sum(comb(m,j)*equalized**j*(1-equalized)**(m-j)
                   for j in range(k,m+1))
    old_local = eligible*F(1,2)**k
    total = sum(per_history.values())
    assert old_local <= total
    return total, old_local, per_history


def bell_check():
    # Use the previous 3-leaf pulse ideal target, not an imposed Bell phase.
    # zero history includes the exact two-round preparation probability.
    n = INPUT["benchmark_cycles"]
    p = F(INPUT["p"])
    c2 = 1-F(INPUT["transfer_given_hot"])
    transmission = sqrt(p*c2**n/(1-p))
    scores = {}
    drifts = {"stable":[(0,0)], "common_half_turn":[(0,0),(1,1)],
              "separate_half_turns":list(itertools.product((0,1),repeat=2))}
    for key, offsets in drifts.items():
        joint = single = 0
        for phase_index, phase_fraction in enumerate(INPUT["holdout_phases_over_pi"]):
            angle = pi * F(phase_fraction)
            for e1,e2 in offsets:
                pair_xx = []
                for eps in (e1,e2):
                    col = OLD["leaf_circuit"]([0]*n,angle+eps*pi,transmission)
                    pair_xx.append((col[0][0].conjugate()*col[1][1]).real)
                joint += (-1)**phase_index*pair_xx[0]*pair_xx[1]/(4*len(offsets))
                if phase_index == 0:
                    single += pair_xx[0]/len(offsets)
        scores[key] = {"one_local_success_times_XX_at_zero":round(single,12) or 0.0,
                       "four_phase_joint_second_harmonic":round(joint,12) or 0.0}
    assert scores["stable"]["four_phase_joint_second_harmonic"] == 1/512
    assert scores["common_half_turn"]["four_phase_joint_second_harmonic"] == 1/512
    assert scores["separate_half_turns"]["four_phase_joint_second_harmonic"] == 0
    return scores


def raw_parent_fixture(weights):
    # Orthogonal normalized output vectors on (parent 0,j=0),
    # (parent 0,j=2), (parent 1,j=1); all other columns are zero.
    v = min(2*weights[0],weights[1],2*weights[2])
    norms = [v/(2*weights[0]),v/(2*weights[2]),v/weights[1]]
    assert max(norms) <= 1
    for z in (1j, -1, (3+4j)/5):
        yes0 = (sqrt(weights[0]*norms[0]), sqrt(weights[2]*norms[1])*z**2)
        assert abs(yes0[0]-sqrt(v/2)) + abs(yes0[1]-sqrt(v/2)*z**2) < 1e-14
        assert abs(sqrt(weights[1]*norms[2])*z-sqrt(v)*z) < 1e-14
    return str(v)


def run():
    rows = {}
    for n in INPUT["cycles_to_compare"]:
        case = {}
        for m,k in INPUT["cases"]:
            total,local,hist = thermal(m,k,n)
            case[f"{m}_to_{k}"] = {"optimal_collective":str(total),
                "filtered_routing_local":str(local),
                "by_number_with_actual_payment":{str(d):str(s) for d,s in hist.items()}}
        rows[str(n)]=case
    total, local, parts = thermal(3,2,2)
    assert (total,local,parts[1]) == (F(23,2048),F(11,1024),F(9,4096))
    a,b = F(3,4),F(1,16)
    two = harmonics(2,a,b)
    assert thermal(2,2,2)[0] == F(1,256)
    balanced = harmonics(2,F(1,2),F(1,2))
    single_tag_c2=F(1,6)
    assert all(sum(single_tag_c2/balanced[j+w] for j in (0,1))==1 for w in (0,1))
    return {"thermal_rows_by_rounds_per_program":rows,"two_zero_histories":{
        "probability":str((a+b)**2),"weights":list(map(str,two)),
        "optimal_conditional":str(min(two)/(a+b)**2)},
        "parent_E_only_collective":raw_parent_fixture(two),
        "two_balanced_programs_one_receiver_phase_dependent_counterexample":{
            "max_uniform_mean":str(check_collective(balanced,1)),
            "one_tag_example_mean":str(2*single_tag_c2),
            "one_tag_example_at_phase_zero":str(4*single_tag_c2)},
        "joint_partner_holdout":bell_check()}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    data=(json.dumps(run(),indent=2,sort_keys=True)+"\n").encode()
    dest=HERE/"results.json"
    if checking:
        if dest.read_bytes()!=data:
            raise SystemExit("2184 result mismatch")
    else:
        dest.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
