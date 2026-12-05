"""Conditional and rotation-weighted Bell witnesses for two trapped atoms."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I2 = np.eye(2)
I4 = np.eye(4)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
up, odd, _, down = I4
phi = (up+down)/math.sqrt(2)
anti = (up-down)/math.sqrt(2)
motion = np.array([0, 1, 1, 0])/math.sqrt(2)


def projector(v):
    return np.outer(v, v.conj())


def probability(rho, effect):
    return np.trace(rho @ effect).real


def rounded(x):
    return round(float(x), 11)


def geometric_endpoints(s, f):
    bend = math.asin(math.sqrt((1-s)/s))
    axis = math.asin(math.sqrt(f))
    angles = (max(0., axis-bend), min(math.pi/2, axis+bend))
    endpoints = []
    fiducial = np.array([math.sqrt(f), math.sqrt(1-f)])
    for angle in angles:
        t = s*math.sin(angle)**2
        main = np.array([math.sqrt(t), math.sqrt(s-t)])
        residual = (fiducial @ main)*fiducial-main
        spare = 1-s-residual @ residual
        assert spare > -1e-14
        vec = (np.kron(phi, main[0]*motion+main[1]*down)
               + np.kron(anti, residual[0]*motion+residual[1]*down)
               + math.sqrt(max(0.,spare))*np.kron(odd,down))
        rho = projector(vec)
        pu, ps, q = projector(up), projector(phi), projector(motion)
        measured = probability(rho, np.kron(pu,q))/probability(rho,np.kron(pu,I4))
        np.testing.assert_allclose([np.trace(rho), measured, probability(rho,np.kron(ps,I4)),
                                    probability(rho,np.kron(ps,q))], [1,f,s,t], atol=1e-13)
        endpoints.append(rounded(t))
    return endpoints


def main():
    s, f = .855, .76
    q, qo = projector(motion), projector(down)
    p = projector(phi)
    same = [(np.kron(I2,I2)+np.kron(a,a))/2 for a in (Z,X,Y)]
    np.testing.assert_allclose((same[0]+same[1]-same[2])/2,p,atol=1e-14)
    for axis, pair in zip((Z,X,Y),same):
        selections = [(I2+v*axis)/2 for v in (1,-1)]
        np.testing.assert_allclose(sum(np.kron(b,b) for b in selections),pair)
    xsum = s-.5
    l = f/2
    a, b = l, .5-l
    records = []
    for x in (max(-a,xsum-b),min(a,xsum+b)):
        def even(diag, coherence):
            return (diag*(projector(up)+projector(down))
                    +coherence*(np.outer(up,down)+np.outer(down,up)))
        rho = np.kron(even(l,x),q)+np.kron(even(.5-l,xsum-x),qo)
        assert np.min(np.linalg.eigvalsh(rho)) > -1e-13
        assert abs(np.trace(rho)-1) < 1e-13
        for v in (up,down):
            np.testing.assert_allclose([probability(rho,np.kron(projector(v),a)) for a in (I4,q)],
                                       [.5,.5*f])
        u = [probability(rho,np.kron(a,q)) for a in same]
        t = probability(rho,np.kron(p,q))
        np.testing.assert_allclose([sum([u[0],u[1],-u[2]])/2,
                                    probability(rho,np.kron(p,I4))],[t,s])
        records.append({"t":rounded(t),"weighted_equal_Z_X_Y":[rounded(v) for v in u]})

    filtered = []
    for initial, eta0, eta1 in ((.76,1/math.sqrt(54),1/math.sqrt(54)), (.19,1.,2/27)):
        mot = initial*q+(1-initial)*qo
        spin = s*p+(1-s)*projector(anti)
        k = np.diag([math.sqrt(eta0),math.sqrt(eta1)])
        local = np.kron(k,k)
        accepted = local @ mot @ local.conj().T
        survival = np.trace(accepted)
        reported = probability(accepted,q)/survival
        np.testing.assert_allclose([survival,reported],[1/54,f],atol=1e-14)
        filtered.append({"true_motional_overlap":initial,
            "true_joint":rounded(probability(np.kron(spin,mot),np.kron(p,q))),
            "survival_given_up_up":rounded(survival),"reported_f":rounded(reported),
            "per_atom_survival_n0_n1":[rounded(eta0),rounded(eta1)]})
    return {"printed_spin_and_conditional_motion":[s,f],
            "ideal_selection_original_sharp_t":geometric_endpoints(s,f),
            "extra_balanced_identical_Z_branches_example":records,
            "local_filter_counterexample":filtered,
            "maximally_entangled_four_level_schmidt_number_ceilings":[.25,.5,.75,1.]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(main(), indent=2)+"\n").encode()
    output = HERE/"independent_results.json"
    if args.check:
        assert raw == output.read_bytes()
    else:
        output.write_bytes(raw)
    print("2110 conditional motion and three spin axes",hashlib.sha256(raw).hexdigest()[:12])
