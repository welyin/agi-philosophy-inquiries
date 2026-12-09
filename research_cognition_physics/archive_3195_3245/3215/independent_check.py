"""Relate the static association energy to mechanical reorganization on a real transfer."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent / "3210/check.py"))
SOURCE = json.loads((HERE.parent / "3203/inputs.json").read_text(encoding="utf-8"))


def evaluate():
    q0 = np.array(OLD["charge"](OLD["START"]))
    x1 = OLD["swap"](OLD["START"], OLD["INP"]["short_core_transfer_3_to_24"])
    q1 = np.array(OLD["charge"](x1))
    assert set(np.where(q0 != q1)[0]) == {3, 24}
    old, new = np.eye(64)[[3,24]]
    ends = np.array(OLD["EDGES"])
    # Independent force-port setting specified in the main report, K=1 at both types.
    site_force = np.sqrt(2*SOURCE["site_relaxation"]/SOURCE["denominator"])
    edge_force = np.sqrt(SOURCE["bond_cross_relaxation"]/SOURCE["denominator"])

    def force(q, n):
        s = q**2
        return np.r_[site_force * (s + n), edge_force*(s[ends[:,0]] + s[ends[:,1]])]

    def relaxed(q, n):
        f = force(q,n)
        return .5*np.dot(q,q) - .5*np.dot(f,f)

    U = (relaxed(q0,new) + relaxed(q1,old) - relaxed(q0,old) - relaxed(q1,new))/2
    delta = force(q1,new) - force(q0,old)
    Ls, Le = np.dot(delta[:64],delta[:64])/2, np.dot(delta[64:],delta[64:])/2
    assert np.allclose([U,Ls,Le],[.64,4,.64])
    # Reproduce the four static energies after adding the other identical fixed sources.
    spectators = np.eye(64)[[6,34,63]].sum(axis=0)
    fixed_U = (relaxed(q0,new+spectators) + relaxed(q1,old+spectators) -
               relaxed(q0,old+spectators) - relaxed(q1,new+spectators))/2
    assert np.isclose(U,fixed_U)
    points = []
    for ws, we in [(.2,.2),(1,1),(4,4),(.2,1)]:
        S = Ls/ws + Le/we
        # Exact Poisson law for all vibrational frequencies; independent energies and overlap.
        points.append({"phonon_energies_Jzz": [ws,we], "mean_quanta": round(float(S),8),
                       "probability_no_final_phonons": float("%.9g"%np.exp(-S)),
                       "probability_upper_from_static_U": round(float(np.exp(-4*U/max(ws,we))),9),
                       "echo_visibility_at_tau_pi_hbar_over_Jzz": float("%.9g"%np.exp(
                           -2*(Ls/ws*np.sin(np.pi*ws/2)**2+Le/we*np.sin(np.pi*we/2)**2)))})
    return {"association_U_over_Jzz": round(float(U),8),
            "universal_lower_reorganization_over_Jzz":round(float(4*U),8),
            "actual_reorganization_site_edge_over_Jzz":[round(float(Ls),8),round(float(Le),8)],
            "points":points}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    evidence = evaluate()
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == evidence
    else:
        path.write_text(json.dumps(evidence,indent=2) + "\n",encoding="utf-8")
