"""Polarisation and recoverability of an angularly resolved EC--E1 cascade."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def cascade(x, incoming_phase=0.0):
    # Rows: photon helicities (+,-). Columns: incident electron up, down along nu.
    # The photon makes an angle arccos(x) with the recoil, opposite to nu.
    sin_theta = math.sqrt(max(0.0, 1-x*x))
    cg1, cg0 = math.sqrt(2/3), math.sqrt(1/3)
    return np.array([[(1-x)*cg1/2, sin_theta*cg0/math.sqrt(2)],
                     [(1+x)*cg1/2, -sin_theta*cg0/math.sqrt(2)]]) @ np.diag(
                         [np.exp(1j*incoming_phase), 1])


def tagged_read(x):
    mat = cascade(x, .71)
    reduced = mat @ mat.conj().T
    np.testing.assert_allclose(reduced, np.diag([(1-x)/3, (1+x)/3]), atol=1e-13)
    u, sv, vh = np.linalg.svd(mat)
    total = sum(sv**2)
    exact = 2*sv[-1]**2/total
    if sv[-1] > 1e-10:
        correct = vh.conj().T @ np.diag(sv[-1]/sv) @ u.conj().T
        recovered = correct @ mat
        np.testing.assert_allclose(recovered, sv[-1]*np.eye(2), atol=1e-13)
        assert np.linalg.norm(correct, ord=2) <= 1+1e-12
    unfiltered = sum(sv)**2/(2*total)
    assert math.isclose(exact, 1-abs(x), abs_tol=1e-12)
    assert math.isclose(unfiltered, (1+math.sqrt(1-x*x))/2, abs_tol=1e-12)
    return {"cosine": x, "relative_Bell_input_density": float(total/2),
            "Stokes_z": float(np.real((reduced[0,0]-reduced[1,1])/total)),
            "conditional_exact_uniform_return": exact,
            "optimal_deterministic_Bell_overlap": unfiltered}


def angular_band(lo, hi):
    # On each tested interval 1-|x| is affine on either side of zero.
    edges = [lo]+([0.] if lo < 0 < hi else [])+[hi]
    returned = sum((b-a)*(2-abs(a)-abs(b))/4 for a,b in zip(edges,edges[1:]))
    # Independent midpoint integral with the singular values of the physical map.
    nodes = np.linspace(lo, hi, 1001)
    check = 0.
    for a,b in zip(nodes,nodes[1:]):
        sv = np.linalg.svd(cascade((a+b)/2), compute_uv=False)
        check += (b-a)*3*sv[-1]**2/2
    assert math.isclose(check, returned, abs_tol=1e-12)
    return {"cosine_limits": [lo,hi], "fraction_of_CG_E1_branch": (hi-lo)/2,
            "exact_return_per_CG_E1_branch": returned,
            "exact_return_given_tag": 2*returned/(hi-lo)}


def polarisation_bound(abs_stokes):
    return {"abs_accepted_Stokes": abs_stokes, "exact_return_upper": 1-abs_stokes,
            "deterministic_entanglement_fidelity_upper":
                (1+math.sqrt(1-abs_stokes**2))/2}


def rounded(obj):
    if isinstance(obj, dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    if isinstance(obj, (float,np.floating)):
        return round(float(obj),12)
    return obj


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    angles = [tagged_read(x) for x in (-1,-.8,0,.8,1)]
    # Input dephasing does not change any photonic record for a half-Bell input.
    m, z = cascade(.8), np.diag([1.,-1.])
    np.testing.assert_allclose(m @ m.T.conj(), m @ z @ (m @ z).conj().T)
    phi = np.eye(2).flatten()/math.sqrt(2)
    plus = abs(phi @ np.kron(np.eye(2),np.eye(2)) @ phi)**2
    minus = abs(phi @ np.kron(z,np.eye(2)) @ phi)**2
    out = {"pure_single_helicity_angular_checks": angles,
           "equal_size_forward_cone_and_transverse_windows":
               [angular_band(.8,1), angular_band(-.1,.1)],
           "conditional_if_same_accepted_port_as_1958_independent_figure":
               [polarisation_bound(.8),polarisation_bound(.5)],
           "protected_or_random_input_phase_after_success":
               [plus,(plus+minus)/2]}
    content = json.dumps(rounded(out),indent=2,sort_keys=True)+"\n"
    dest = Path(__file__).with_name("independent_results.json")
    if args.check:
        if dest.read_text(encoding="utf-8") != content:
            raise ValueError("Independent results changed")
    else:
        dest.write_text(content,encoding="utf-8")
    print("2220 independent",hashlib.sha256(content.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
