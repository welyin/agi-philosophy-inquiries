"""Sharp three-flavour contraction domain and two different charged-current outputs."""

from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

OUT = Path(__file__).resolve().with_name("independent_results.json")


def obs(h):
    h2 = h @ h
    return float(h[0,0].real), float(h2[0,0].real), float(np.trace(h2).real)


def square_root(h):
    val, vec = np.linalg.eigh(h)
    return (vec*np.sqrt(np.maximum(val, 0))) @ vec.conj().T


def check_domain():
    total = 0
    eye = np.eye(3)
    for a in (.12, .5, .875):
        for fraction in (0, .25, .8, 1):
            s = a*(1-a)*fraction
            z = np.sqrt(s/2)*np.array([1, 1j])
            zz = np.outer(z,z.conj())
            lo, hi = zz/a, np.eye(2)-zz/(1-a)
            d = a*a+s
            lower, upper = (d/a)**2, 2+((a-d)/(1-a))**2
            for t in (0, .3, .66, 1):
                h = np.zeros((3,3), complex)
                h[0,0], h[1:,0], h[0,1:] = a, z, z.conj()
                h[1:,1:] = (1-t)*lo+t*hi
                observed_a, observed_d, observed_t = obs(h)
                assert abs(observed_a-a)<1e-12 and abs(observed_d-d)<1e-12
                assert lower-1e-12 <= observed_t <= upper+1e-12
                if t == 0:
                    assert abs(observed_t-lower) < 1e-12
                if t == 1:
                    assert abs(observed_t-upper) < 1e-12
                    assert np.linalg.matrix_rank(eye-h, tol=1e-10)==1
                eigen = np.linalg.eigvalsh(eye-h)
                assert min(eigen) >= -1e-12 and max(eigen) <= 1+1e-12
                assert eigen[1] >= (1-a)*(upper-observed_t)/4-1e-12
                v, w = square_root(h), square_root(eye-h)
                dilation = np.block([[v,w],[w,-v]])
                assert np.allclose(dilation @ dilation.conj().T, np.eye(6), atol=2e-8)
                total += 1
    return total


def calculate():
    count = check_domain()
    a, z = Q(7,8), Q(1,16)
    d, t = a*a+z*z, 3*a*a+2*z*z
    for column in (1,2):
        h = np.eye(3)*float(a)
        h[0,column] = h[column,0] = float(z)
        assert np.allclose(obs(h), [float(a),float(d),float(t)])
        assert np.allclose(np.linalg.eigvalsh(h), [13/16,14/16,15/16])
        n = square_root(h)
        overlap = abs(n[0] @ n[1].conj())**2/(h[0,0]*h[1,1])
        assert abs(overlap - (1/196 if column == 1 else 0)) < 1e-13
    lo, hi = (d/a)**2, 2+((a-d)/(1-a))**2
    a_min, a_max = a-Q(3,1000), a+Q(3,1000)
    d_max, t_max = d+Q(3,1000), t+Q(1,100)
    deficit = 2+max(0,(a_min-d_max)/(1-a_min))**2 - t_max
    return {"constructive_domain_cases": count,
            "benchmark": {"a": str(a), "W_squared_coefficient": str(a*a), "D": str(d),
                          "T": str(t), "T_min": str(lo), "T_max": str(hi),
                          "certified_lambda2_of_defect_lower": str((1-a)*(hi-t)/4),
                          "actual_defect_eigenvalues_desc": ["3/16","1/8","1/16"],
                          "normalized_mu_to_e_at_zero": ["1/196", "0"]},
            "bounded_input_uncertainties": {"radius_a_D_T": [.003,.003,.01],
                "certified_second_defect_lower": round(float((1-a_max)*deficit/4),10)},
            "propagation_operator_error_at_most_1_over_56":
                {"mu_e_lower_A": "9/3136", "mu_e_upper_B": "1/3136"},
            "NOMAD_published_selected_candidates": {"electron": 5584, "muon": 472378,
                "raw_ratio": round(5584/472378,10)}}


data = (json.dumps(calculate(), ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode()
if "--check" in sys.argv:
    if data != OUT.read_bytes():
        raise SystemExit("stored results differ")
else:
    OUT.write_bytes(data)
print(hashlib.sha256(data).hexdigest()[:12])
