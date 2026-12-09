"""Noncommuting geometry records, original partners and a resonant LC exchange."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def run():
    energy_hz, freq = 4.35e9, [137e6, 147e6]
    h_si = 6.62607015e-34
    ratio = [f/(2*energy_hz) for f in freq]
    costs = [math.hypot(1, r)/2 for r in ratio]
    x = np.array([[0,1], [1,0]], complex)
    z = np.diag([1.,-1.])
    eye = np.eye(2)
    # Basis with positive then negative Y eigenstate as the two matter coordinates.
    uy = np.array([[1,1],[1j,-1j]])/math.sqrt(2)
    g = sum(ratio)/2
    left = uy.conj().T @ ((z+g*x)/2) @ uy
    right = uy.conj().T @ ((-z+g*x)/2) @ uy
    rows = []
    for v in (0., 0.02, 0.4, 1.):
        probabilities = np.array([(1+v)/2, (1-v)/2])
        psi = np.diag(np.sqrt(probabilities)).flatten()
        mirrors = [math.sqrt(1-v*v)*op.T for op in (left,right)]
        errors = []
        for c, h in zip(mirrors, (left,right)):
            residual = np.kron(c,eye)-np.kron(eye,h)
            errors.append(float(np.linalg.norm(residual @ psi)))
        matter_comm = left@right-right@left
        avg = float(np.imag(np.trace(np.diag(probabilities) @ matter_comm)))
        joint_norm = float(np.linalg.norm(np.kron(eye,matter_comm) @ psi))
        assert math.isclose(avg, g*v, rel_tol=1e-12, abs_tol=1e-14)
        target = v*math.hypot(1,g)/2
        assert max(abs(e-target) for e in errors) < 1e-12
        rows.append(dict(v_Y=v, signed_comm_over_iDelta2=round(avg, 14),
                         commutator_vector_norm_over_Delta2=joint_norm,
                         achieved_rms_error_over_gap=[round(e,14) for e in errors]))
    return dict(source_gap_GHz=energy_hz/1e9, measured_fit_base_frequency_MHz=[f/1e6 for f in freq],
                J_over_gap_ratio=ratio, operator_error_over_gap_per_unit_signed_visibility=costs,
                abs_signed_visibility_limit_for_one_percent_gap=[.01/costs[1],.01/costs[0]],
                ideal_peak_current_W_per_unit_signed_visibility=[h_si*energy_hz*math.pi*f for f in freq],
                optimal_mirror_examples=rows, exact_mirror_original_position_Bell_fidelity=0.25)


def agree(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agree(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(agree(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-22)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    values = run()
    if parser.parse_args().check:
        assert agree(values,json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3068 noncommuting-record bound, partner loss and independent LC frequency checks passed")
    else:
        print(json.dumps(values, indent=2))
