"""Two measured orbital embeddings with one U(1) field and identical dispersions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def hamiltonian(k, vector, bond, intracell, axial):
    phase = np.exp(1j * (np.dot(vector[:2], bond)))
    return (-2*axial*math.cos(k-vector[2])*np.eye(2)
            -intracell*np.array([[0, phase.conjugate()], [phase, 0]]))


def cell(bond):
    t, axial, k = 1.2, 0.23, 0.6
    e, basis = np.linalg.eigh(hamiltonian(k, np.zeros(3), bond, t, axial))
    g, excited = basis[:, 0], basis[:, 1]
    rows = []
    for name, pol in [("x", [1., 0.]), ("y", [0., 1.]),
                      ("diagonal_plus", np.array([1., 1.])/math.sqrt(2)),
                      ("diagonal_minus", np.array([1., -1.])/math.sqrt(2))]:
        projection = np.dot(bond, pol)
        direction = np.append(pol, 0.)
        delta = 1e-4
        h = hamiltonian(k, np.zeros(3), bond, t, axial)
        plus = hamiltonian(k, delta*direction, bond, t, axial)
        minus = hamiltonian(k, -delta*direction, bond, t, axial)
        j = (minus-plus)/(2*delta)
        contact = (plus+minus-2*h)/delta**2
        line = abs(np.vdot(excited, j@g))**2
        required_contact = 2*line/(e[1]-e[0])
        assert math.isclose(np.vdot(g, contact@g).real, required_contact, abs_tol=1e-7)
        assert math.isclose(line, (t*projection)**2, abs_tol=1e-8)
        rows.append({"axis": name, "optical_line_current_squared": (t*projection)**2,
                     "contact": t*projection**2})
    q = np.array([1.3, 1.3])
    phase = np.dot(q, bond)
    rho = np.diag(np.exp(0.5j*np.array([-phase, phase])))
    rho_eg = np.vdot(excited, rho@g)
    # With a change of eigenvector phase the current and density change together.
    directed_current = t*np.array([[0, -1j], [1j, 0]])
    current_q = np.vdot(excited, directed_current@g)*np.array(bond)*np.sinc(phase/(2*np.pi))
    assert abs(np.dot(q,current_q)-(e[1]-e[0])*rho_eg) < 1e-12
    return {"bond": list(bond), "energies_at_kz": e.tolist(), "axial_group_velocity": 2*axial*math.sin(k),
            "optical": rows, "finite_q_density_line": float(abs(rho_eg)**2)}


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(x) for x in obj]
    return float(format(obj, ".9g")) if isinstance(obj, float) else obj


def run():
    plus, minus = cell((.3,.4)), cell((.3,-.4))
    p, m = plus["optical"], minus["optical"]
    assert all(np.isclose(p[i]["contact"],m[i]["contact"]) for i in (0,1))
    assert np.allclose(plus["energies_at_kz"],minus["energies_at_kz"])
    ratio = p[2]["optical_line_current_squared"]/m[2]["optical_line_current_squared"]
    assert math.isclose(ratio, 49.)
    return {"positive_embedding": plus, "reflected_embedding": minus, "diagonal_optical_ratio": ratio,
            "finite_q_density_ratio": plus["finite_q_density_line"]/minus["finite_q_density_line"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(run())
    target = ROOT/"independent_results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("3115 independent embedded current, contact and charge form factor verified")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
