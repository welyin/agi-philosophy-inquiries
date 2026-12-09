"""Independent state-vector check for the equilibrium thermal receipt, including memory."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TRIT = np.arange(-1, 2)
BASIS = list(itertools.product(range(3), range(2), range(2)))


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def gate(left_right, probability, phase):
    u = np.eye(len(BASIS), dtype=complex)
    for left, right, group in left_right:
        idx = [BASIS.index(left), BASIS.index(right)]
        q = probability[group]
        z = np.exp(1j * phase)
        u[np.ix_(idx, idx)] = [[math.sqrt(1-q), -z.conjugate()*math.sqrt(q)],
                                [z*math.sqrt(q), math.sqrt(1-q)]]
    return u


def joint_table(p, low, high_by_c, high_gap, with_preparation=False):
    low_gap = 2.0
    inv_temp = math.log(2)/low_gap
    levels = np.array([0., low_gap, low_gap+high_gap])
    rho = np.exp(-inv_temp*levels)
    rho /= sum(rho)
    s = 1/(1+math.exp(inv_temp*high_gap))
    low_pairs = [((0,1,j), (1,0,j), 0) for j in range(2)]
    high_pairs = [((1,i,1), (2,i,0), i) for i in range(2)]
    u = gate(high_pairs, high_by_c, -.93) @ gate(low_pairs, [low], .71)
    energies = np.array([levels[r]+low_gap*i+high_gap*j for r,i,j in BASIS])
    np.testing.assert_allclose(u @ u.conj().T, np.eye(len(BASIS)), atol=1e-14)
    np.testing.assert_allclose((energies[:,None]-energies)*u, 0, atol=1e-14)
    table = np.zeros((2,3,3))
    for incoming,(r,i,j) in enumerate(BASIS):
        prob = rho[r] * (p if i else 1-p) * (s if j else 1-s)
        for outgoing,(_,i1,j1) in enumerate(BASIS):
            table[i,i1-i+1,j1-j+1] += prob*abs(u[outgoing,incoming])**2
    return table if with_preparation else table.sum(axis=0)


def pointer(probs, visibility, high_gap):
    # Sum over the calorimeter A and both possible comparison partners.
    score = 0.0
    for ia, ib in itertools.product(range(3), repeat=2):
        a, b = TRIT[ia], TRIT[ib]
        score += high_gap*a*visibility*np.sign(a-b)*probs[ia]*probs[ib]
    return score


def calculate():
    earlier = read("../../archive_2878_2896/2888/results.json")
    visibility = read("../../archive_2878_2896/2887/results.json")["correlation"]
    p0, p, gap = 1/3, .45, 3.2
    out = {}
    for name, low, high in [("archived",1.,1.), ("partial",.37,.61)]:
        table = joint_table(p0, low, [high,high], gap)
        high_dist = (1-(p-p0)*TRIT/(p0*(1-p0))) @ table
        direct = joint_table(p,low,[high,high],gap).sum(axis=0)
        np.testing.assert_allclose(high_dist, direct, atol=1e-14, rtol=0)
        cost = gap * high_dist @ TRIT
        score = pointer(high_dist, visibility, gap)
        if name == "archived":
            ref = earlier["cases"]["positive_temperature_hot"]
            np.testing.assert_allclose(table,earlier["cases"]["matched"]["joint_low_high_trits"],
                                       atol=1e-14, rtol=0)
            np.testing.assert_allclose([cost,score],[ref["mean_heat_low_high"][1],
                                       ref["covariance_heat_with_N_L_minus_D"]],atol=2e-14,rtol=0)
        out[name] = {"high_distribution":high_dist.tolist(),"heat":cost,"linked_covariance":score}

    # At p0 the two mixtures have exactly the same joint low-high table, X identically zero.
    # Reading the outgoing low slot to choose the high gate violates the separation premise.
    gated = [[.4,.4],[.25,.7]]
    eq_tables = [joint_table(p0, 0., v, gap) for v in gated]
    np.testing.assert_allclose(eq_tables[0], eq_tables[1], atol=2e-15, rtol=0)
    probs = [joint_table(p,0.,v,gap).sum(axis=0) for v in gated]
    for response, expected in zip(gated, probs):
        tagged = joint_table(p0, 0., response, gap, with_preparation=True)
        tagged_high = tagged.sum(axis=1)
        prediction = (1-p)/(1-p0)*tagged_high[0] + p/p0*tagged_high[1]
        np.testing.assert_allclose(prediction, expected, rtol=0, atol=2e-15)
    scores = [pointer(q,visibility,gap) for q in probs]
    assert abs(scores[1]-scores[0]) > .001
    out["controlled_high_contact"] = {"changed_upper_probability":probs[1][-1]-probs[0][-1],
                                      "pointer_covariances":scores}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    current = calculate()
    if parser.parse_args().check:
        expected = read("independent_results.json")
        assert current.keys() == expected.keys()
        for case in current:
            assert current[case].keys() == expected[case].keys()
            for key in current[case]:
                np.testing.assert_allclose(current[case][key], expected[case][key],
                                           rtol=2e-12, atol=1e-15)
        print("2900 independent unitary, archive and hidden-control checks passed")
    else:
        print(json.dumps(current, indent=2, allow_nan=False))
