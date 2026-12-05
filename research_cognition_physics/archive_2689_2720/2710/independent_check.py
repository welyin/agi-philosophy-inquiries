"""Two late partners served by a single portable token type, two copies per job."""
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])


def gate(axis, angle):
    return np.cos(angle)*I + 1j*np.sin(angle)*axis


def scale(matrix):
    return np.sqrt(np.trace(matrix.conj().T @ matrix).real/2)


def receive(chip, u, coeff, sign):
    # The only data-dependent gate in this conversion is the original unknown X pulse.
    # The 00 program sector queries it on a known Z probe; all others bypass.
    probe = np.array([1., 0.])
    joint = np.kron(np.kron(chip, chip), probe)
    queried = np.eye(8, dtype=complex)
    queried[:2,:2] = u
    observed_zero = (queried @ joint).reshape(4,2)[:,0]
    transform = np.array([[0,1,1,0],[sign*coeff,0,0,1]], dtype=complex)
    transform /= np.sqrt(max(2., 1.+coeff**2))
    assert np.linalg.norm(transform, 2) < 1+1e-13
    return transform @ observed_zero


def final_use(sequence_chip, u, v, cargo):
    # Equal-amplitude labels choose I (chip projects to 1), U or V (chip projects to 0).
    # All three labels erase into the same physical success row.
    f = np.ones(3)/np.sqrt(3)
    e = np.array([1.,0.,0.])
    vprep = e-f
    prep = np.eye(3) - 2*np.outer(vprep,vprep)/np.dot(vprep,vprep)
    select = np.zeros((12,12),dtype=complex)
    for i, op in enumerate((I,u,v)):
        select[4*i:4*i+4,4*i:4*i+4] = np.kron(X if i==0 else I,op)
    effective = np.kron(prep.T,np.eye(4)) @ select @ np.kron(prep,np.eye(4))
    # First program-register path starts at label 0 and first final chip result is selected.
    clean = effective[:2,:4] @ np.kron(sequence_chip.reshape(2,1),I)
    return np.kron(clean,I) @ cargo


def run():
    phis = (0.14, 0.34)
    c = np.cos(phis)
    coeff = 2*(c[0]-c[1])
    cases = []
    cargo = np.array([0.54, 0.16j, -0.41, 0.57j])
    cargo /= np.linalg.norm(cargo)
    errs = []
    for theta in (-0.31, -0.08, 0.12, 0.26):
        u = gate(X,theta)
        roots = np.sqrt(2*(1+c*np.cos(theta)))
        y = float(sum(roots))
        chip = np.array([1,y])/np.sqrt(1+y*y)
        for i,phi in enumerate(phis):
            # Actual finite Galois orbit: can a ratio of two affine functions of y encode r_i?
            rows = []
            for s, t in product((-1,1), repeat=2):
                signs = np.array([s,t])
                Yval, Rval = np.dot(signs, roots), signs[i]*roots[i]
                rows.append([1, Yval, -Rval, -Yval*Rval])
            determinant = abs(np.linalg.det(rows))
            assert abs(determinant/(16*np.prod(roots)**2)-1) < 1e-12
            sequence = receive(chip, u, coeff, 1 if i==0 else -1)
            p = np.linalg.norm(sequence)**2
            errs.append(np.linalg.norm(sequence/np.sqrt(p) - np.array([1,roots[i]])/np.sqrt(1+roots[i]**2)))
            v = gate(Y,phi)
            final = final_use(sequence/np.sqrt(p),u,v,cargo)
            p_final = np.linalg.norm(final)**2
            target = roots[i]*I+u+v
            errs.append(np.linalg.norm(final/np.sqrt(p_final)-np.kron(target/scale(target),I) @ cargo))
            cases.append({"theta":theta, "late_partner":i+1,
                          "two_chip_calibration_success":round(float(p),12),
                          "including_actual_cargo_delivery":round(float(p*p_final),12),
                          "one_chip_obstruction_determinant":round(float(determinant),9)})
    assert min(z["including_actual_cargo_delivery"] for z in cases)>0.04
    assert max(errs)<1e-12
    return {"round":2710,"independent":True,"menu_angles":phis,"calibration_types":1,
            "copies_per_job":2,"trials":cases,"maximum_joint_error_12dp":round(float(max(errs)),12)}


if __name__=="__main__":
    result=run()
    file=Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert json.dumps(result,sort_keys=True)==json.dumps(json.loads(file.read_text(encoding="utf-8")),sort_keys=True)
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2710 independent PASS", hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
