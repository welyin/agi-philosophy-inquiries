"""Physical energy balance and all 21 shape derivatives of wrapped type-I sources."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def symmetric_powers(g):
    eigen, vectors = np.linalg.eigh(g)
    return ((vectors * np.sqrt(eigen)) @ vectors.T, (vectors / np.sqrt(eigen)) @ vectors.T)


def wrapping_basis(m):
    # Only the first two entries of our primitive magnetic covectors are nonzero.
    p, q = m[:2]
    assert math.gcd(int(p), int(q)) == 1 and np.all(m[2:] == 0)
    return np.column_stack((np.array([-q, p, 0, 0, 0, 0]), np.eye(6)[:, 2:]))


def masses(g, phi, n, basis):
    # In units with wrapping-independent reference tensions set to one.
    weyl = np.linalg.det(g)**(-0.25)
    one = weyl * math.exp(-phi/2) * math.sqrt(n @ g @ n)
    five = weyl * math.exp(phi/2) * math.sqrt(np.linalg.det(basis.T @ g @ basis))
    return np.array([one, five])


def basis_symmetric():
    matrices = []
    for i in range(6):
        for j in range(i, 6):
            a = np.zeros((6, 6))
            a[i, j] = a[j, i] = 1. if i == j else 1/math.sqrt(2)
            matrices.append(a)
    return matrices


def shape_test(sample, n, imbalances):
    shear = sample["shear"]
    if shear == "sqrt2/5":
        shear = math.sqrt(2)/5
    g = np.eye(6)
    g[0, 1] = g[1, 0] = shear
    m = np.array(sample["magnetic_covector"])
    basis = wrapping_basis(m)
    sq, inv = symmetric_powers(g)
    assert np.isclose(np.linalg.det(basis.T @ g @ basis), np.linalg.det(g) * (m @ np.linalg.solve(g, m)))
    root = sq @ n
    normal = inv @ m
    chi = (root @ normal)**2 / ((root @ root)*(normal @ normal))
    # Numerical derivatives of an actual sum of induced DBI volumes with
    # fixed inventory while taking each derivative; independent of projectors.
    mats = basis_symmetric()
    metric = np.zeros((22, 22))
    metric[0, 0] = 0.5
    traces = np.array([np.trace(a) for a in mats])
    metric[1:, 1:] = np.eye(21) + np.outer(traces, traces)/2
    step = 2e-5
    center = masses(g, 0, n, basis)
    derivatives = []
    for delta in imbalances:
        amount = np.array([(1+delta)/2, (1-delta)/2]) / center
        def log_total(matrix, phi):
            return math.log(amount @ masses(matrix, phi, n, basis))
        charge = [(log_total(g, step)-log_total(g, -step))/(2*step)]
        for a in mats:
            change = 2*sq @ a @ sq
            charge.append((log_total(g+step*change, 0)-log_total(g-step*change, 0))/(2*step))
        residual = 2 * np.dot(charge, np.linalg.solve(metric, charge))
        exact = 1-chi + (2+chi)*delta**2
        assert abs(residual-exact) < 2e-8
        derivatives.append({"delta":delta, "scalar_over_tensor":exact,
                            "full_metric_fd":float(residual), "normalized_light_over_slow":1/(1+exact)})
    return {"shear":shear, "integer_pairing":int(n @ m), "chi":float(chi),
            "min_scalar_over_tensor":float(1-chi), "rows":derivatives}


def static_probes(delta):
    return {"delta":delta, "same_sample_slow_over_tensor":1+3*delta**2,
            "D1_neutral_slow_over_tensor":1+3*delta, "D5_neutral_slow_over_tensor":1-3*delta,
            "normalized_light_over_same_sample_slow":1/(1+3*delta**2)}


def run(c):
    parent = json.loads((HERE/c["parent"]).read_text(encoding="utf-8"))
    r, s = parent["R_times_Ms"], parent["radius_ratio"]
    ratio = c["minimal_D5_covering_multiplicity_relative_to_D1"] * r**4
    catalogs = []
    for key in ("baseline_pair_counts_in_units_of_mass_ratio","offset_pair_counts_in_units_of_mass_ratio"):
        x, y = c[key]
        n1, n5 = int(ratio*x), y
        assert n1 == ratio*x
        delta = (n1-ratio*n5)/(n1+ratio*n5)
        catalogs.append({"D1_count_each_sign":n1, "D5_count_each_sign":n5, **static_probes(delta)})
    mass_factor = np.array([1/s**2, s**2])
    new_delta = (mass_factor[0]-mass_factor[1])/sum(mass_factor)
    assert abs(new_delta + math.tanh(2*math.log(s))) < 1e-14
    window = c["finite_window"]
    shift = 16 * window["time_over_d"]**2/window["d_over_GM_total"]
    assert shift < 1/8
    # Two time units of flight are included; constituent forces are bounded
    # with all separations at least half their initial lower bound d.
    assert window["time_over_d"] > 2*window["probe_distance_over_d"]
    return {"minimal_mass_ratio_D5_D1_at_parent":ratio, "physical_inventory":catalogs,
            "fixed_inventory_radius_change":{"four_dimensional_gauge_coupling_ratio":1,
                "gs_new":parent["gs"]*s**6, "mass_factors_D1_D5":mass_factor.tolist(),
                "total_mass_factor":np.mean(mass_factor), **static_probes(new_delta)},
            "metric_tests":{a["name"]:shape_test(a,np.array(c["n"]),c["energy_imbalances"]) for a in c["shapes"]},
            "finite_window":{"size_over_readout_distance":window["cloud_radius_over_d"]/window["probe_distance_over_d"],
                "displacement_over_d_bound":shift}}


def compare(a,b):
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(compare(a[k],v) for k,v in b.items())
    if isinstance(b,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=8e-8,abs_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path=HERE/"results.json"
    if args.check:
        assert compare(json.loads(path.read_text(encoding="utf-8")),result)
        print("3327 checked")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
