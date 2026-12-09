"""Test strain parity of the full two-cargo block and the temperature transfer of a marked diagonal probe."""
import argparse
import importlib.util
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def entropy(p):
    return -p * math.log(p) - (1-p) * math.log1p(-p)


def material(c, data, reference, strain, corner):
    module_spec = importlib.util.spec_from_file_location("old_local", HERE / c["molecular_block"])
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    _, local, _, _ = module.build(2, data["layout"], reference)
    local = local - local[0, 0] * np.eye(len(local))
    # A full relative momentum block of a separate three-cell numerical control.
    size = 3
    axes = np.array([[math.cosh(strain), math.sinh(strain), 0],
                     [math.sinh(strain), math.cosh(strain), 0], [0, 0, 1]])
    lengths = np.linalg.norm(axes, axis=0)
    gram = (axes / lengths).T @ (axes / lengths)
    angular = sum(gram[i,j]**2 for i,j in itertools.combinations(range(3), 2))
    upper = data["single_bond_half_gap_at_l_over_a_0p9"]
    lower = data["single_bond_half_gap_at_l_over_a_1p1"]
    kappa = math.log(upper/lower) / 0.2
    hopping = math.sqrt(upper*lower) * np.exp(-kappa*(lengths-1))
    momenta = np.array(list(itertools.product(range(size), repeat=3))) * (2*math.pi/size)
    K = np.array([2*math.pi/size, 0, 0])
    energies = -2 * (np.cos(momenta) + np.cos(K - momenta)) @ hopping
    m = len(energies)
    H = np.zeros((m+len(local)-1, m+len(local)-1))
    H[:m,:m] = np.diag(energies)
    H[m:,m:] = local[1:,1:] + corner * angular * np.eye(len(local)-1)
    H[:m,m:] = local[0,1:] / math.sqrt(m)
    H[m:,:m] = H[:m,m:].T
    return H


def calculate(c):
    s = c["s"]
    p,q,z = c["dimensions_in_cell_units"]
    base = json.loads((HERE/c["base_material"]).read_bytes())
    ref = json.loads((HERE/c["calibrated_light_and_recoil"]).read_bytes())
    hi = base["single_bond_half_gap_at_l_over_a_0p9"]
    lo = base["single_bond_half_gap_at_l_over_a_1p1"]
    J0 = math.sqrt(hi*lo)
    kappa = math.log(hi/lo)/0.2
    def area(t):
        x = math.sqrt(2)*p*math.exp(t)
        y = math.sqrt(2)*q*math.exp(-t)
        return 2*(x*y + z*(x+y))
    area_delta = area(s)-area(-s)
    area_hw = 2*c["max_area_error_each_a2"]
    e = math.sqrt(math.log(2*c["number_of_settings"]/c["joint_failure"]) /
                  (2*c["trials_per_probe_setting"])) + c["total_systematic_probability_error"]
    finite_control = []
    for corner in (0.,c["corner_alternative"]):
        left = material(c,base,ref,-s,corner)
        right = material(c,base,ref,s,corner)
        assert np.array_equal(left,right)
        es,V = np.linalg.eigh(left)
        et,W = np.linalg.eigh(right)
        weights = np.exp(-4*(es-es[0]))
        weights2 = np.exp(-4*(et-et[0]))
        residual = np.linalg.norm((V*(weights/weights.sum()))@V.T -
                                  (W*(weights2/weights2.sum()))@W.T,ord=2)
        finite_control.append(float(residual))
    rows = []
    for beta in c["beta"]:
        readings = []
        for t in (-s,s):
            j = J0*math.exp(-kappa*math.expm1(t))
            y = beta*j
            prob = 1 / (1+math.exp(2*y))
            assert e < prob < 0.5-e
            readings.append({"J":j, "prob":prob, "entropy":entropy(prob),
                             "entropy_range":[entropy(prob-e),entropy(prob+e)],
                             "U":-j*math.tanh(y), "F":-math.log(2*math.cosh(y))/beta})
        first,last = readings
        dS = last["entropy"]-first["entropy"]
        bounds = [last["entropy_range"][0]-first["entropy_range"][1],
                  last["entropy_range"][1]-first["entropy_range"][0]]
        assert math.isclose(last["U"]-first["U"]-(last["F"]-first["F"]), dS/beta, abs_tol=1e-14)
        assert bounds[0] > 0
        sigma_range = [bounds[0]/(area_delta+area_hw),bounds[1]/(area_delta-area_hw)]
        rows.append({"beta":beta,"minus_plus":readings,"entropy_difference":dS,"difference_range":bounds,
                     "conditional_reversible_heat":dS/beta,"slope":dS/area_delta,"slope_range":sigma_range})
    assert rows[0]["slope_range"][1] < rows[1]["slope_range"][0]
    return {"areas":[area(-s),area(s)],"difference":area_delta,"probability_halfwidth":e,
            "finite_model_density_residuals":finite_control,"temperatures":rows}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: verify(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): verify(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-11,abs_tol=1e-13)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    opts = cli.add_mutually_exclusive_group(required=True)
    opts.add_argument("--write",action="store_true"); opts.add_argument("--check",action="store_true")
    args = cli.parse_args()
    data = calculate(json.loads((HERE/"inputs.json").read_bytes()))
    target = HERE/"results.json"
    if args.write:
        target.write_text(json.dumps(data,indent=2) + "\n",encoding="utf8")
    else:
        verify(data,json.loads(target.read_bytes()))
        print("2952 identical material Gibbs states, distinct boundary areas and two-temperature marked probe verified.")
