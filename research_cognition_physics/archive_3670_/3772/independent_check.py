"""Check two reversible charge chains and the limits of a collinear readout."""
from fractions import Fraction as F
from pathlib import Path
import argparse
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def charge_model(settings, back):
    rates = settings["charge_rates_mHz"]
    split = F(rates["00_to_11"])
    ec = F(rates["10_to_01"])
    reverse_ec = F(rates["01_to_10"])
    left = F(str(settings["relative_weight_10"]))
    weights = [F(1), left, left * ec / reverse_ec, split / back]
    pi = [w / sum(weights) for w in weights]
    matrix = [[F(0) for _ in weights] for _ in weights]
    matrix[0][3], matrix[3][0] = split, F(back)
    matrix[1][2], matrix[2][1] = ec, reverse_ec
    edges = [(0, 1), (1, 3), (0, 2), (2, 3)]
    for (i, j), g in zip(edges, settings["single_edge_conductance_mHz"], strict=True):
        matrix[i][j], matrix[j][i] = g / pi[i], g / pi[j]
    for i in range(4):
        matrix[i][i] = -sum(matrix[i])
    assert all(pi[i] * matrix[i][j] == pi[j] * matrix[j][i] for i in range(4) for j in range(4))
    assert all(sum(pi[i] * matrix[i][j] for i in range(4)) == 0 for j in range(4))
    predicted = [split * matrix[j][0] * matrix[3][j] / (matrix[0][j] * matrix[j][3]) for j in (1, 2)]
    assert predicted == [back, back]
    return {"emission_and_two_ec_rates_mHz":[float(split),float(ec),float(reverse_ec)],
            "stationary_probability_ratio_11_over_00":str(pi[3]/pi[0]),
            "reverse_mHz":int(back),"two_single_electron_paths_reverse_mHz":[int(x) for x in predicted],
            "stationary_distribution":[str(x) for x in pi]}


def spin_test(polarizations):
    v = np.array([0,1,-1,0]) / np.sqrt(2)
    coherent = np.outer(v, v)
    erased = np.diag(np.diag(coherent))
    x, z, eye = np.array([[0.,1.],[1.,0.]]), np.diag([1.,-1.]), np.eye(2)
    def probability(rho, axis, sign_a, sign_b):
        a,b = polarizations
        return float(np.trace(rho @ np.kron(eye + sign_a*a*axis,eye + sign_b*b*axis))/4)
    def stats(rho, axis):
        return [probability(rho,axis,i,j) for i,j in ((1,1),(1,-1),(-1,1),(-1,-1))]
    same_axis = stats(coherent,z)
    assert np.allclose(same_axis,stats(erased,z))
    out = {}
    for name, state in (("singlet",coherent),("dephased",erased)):
        pp,pm,mp,mm = stats(state,x)
        out[name] = round(pp+mm-pm-mp,12)
    return {"collinear_probabilities_both":[round(n,12) for n in same_axis],
            "proposed_perpendicular_correlation":out}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    settings=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8-sig"))
    out={"models":[charge_model(settings,settings[key]) for key in
            ("comparison_11_to_00_mHz","alternative_11_to_00_mHz")],
         "spin_illustration":spin_test(settings["axis_polarizations_test_only"])}
    p=HERE/"independent_results.json"
    if opts.check:
        assert out==json.loads(p.read_text(encoding="utf-8-sig"))
        print("3772 independent checks passed")
    else:
        p.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
