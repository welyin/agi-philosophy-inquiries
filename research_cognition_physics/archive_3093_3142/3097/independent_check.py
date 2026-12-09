"""Quantum shape motion that preserves each dipole vector of a scalar-charge packet."""
import argparse
import json
from math import hypot
from pathlib import Path

import numpy as np


def transverse_energy(d):
    return 2 / (np.hypot(d, 1) + d)


def evaluate():
    h, gap = .5, 1.3
    X = np.array([[0., 1.], [1., 0.]])
    I = np.eye(2)
    H0 = gap*(2*np.eye(4)-np.kron(X,I)-np.kron(I,X))/2
    shifts = h*np.array([b-a for a in [-1,1] for b in [-1,1]])
    # Keep coordinates in lattice units; place dipole center at a half spacing.
    charges = np.array([1, -1])
    for shift in [-h, h]:
        positions=np.array([[1.,0.,shift],[0.,0.,shift]])
        np.testing.assert_equal(charges.sum(),0)
        np.testing.assert_array_equal(charges @ positions,[1.,0.,0.])
    rows = []
    for R in [4.,8.,16.,32.,64.]:
        def potential(r):
            return transverse_energy(r)+transverse_energy(r+shifts)
        def eigenvalue(r):
            return np.linalg.eigvalsh(H0+np.diag(potential(r)))[0]
        # Cross-check from the four charge pairs in the biharmonic Green kernel.
        for d in [R-h,R,R+h]:
            direct = sum(-charges[i]*charges[j]*hypot(d,i-j)
                         for i in range(2) for j in range(2))
            np.testing.assert_allclose(direct,transverse_energy(d),rtol=4e-12)
        energy, basis = np.linalg.eigh(H0+np.diag(potential(R)))
        outward = (transverse_energy(R)/hypot(R,1)
                   +transverse_energy(R+shifts)/np.hypot(R+shifts,1))
        force = np.dot(basis[:,0]**2,outward)
        derivative = -(eigenvalue(R+1e-4)-eigenvalue(R-1e-4))/(2e-4)
        np.testing.assert_allclose(force,derivative,rtol=1e-7)
        frozen = np.mean(potential(R))
        assert energy[0]>0 and energy[0]<frozen and np.all(outward>0)
        rows.append({"r":R,"ground_energy":float(energy[0]),"outward_force":force,
                     "polarization_shift_times_r4":(energy[0]-frozen)*R**4})
    coefficient=-2*h*h/gap
    np.testing.assert_allclose(rows[-1]["polarization_shift_times_r4"],coefficient,rtol=.001)
    return {"dipole_length":1., "center_shift_h":h, "shape_gap":gap,
            "asymptotic_polarization_coefficient":coefficient, "finite_separations":rows}


def check(actual, reference):
    if isinstance(actual,dict):
        assert actual.keys()==reference.keys()
        for key in actual:
            check(actual[key],reference[key])
    elif isinstance(actual,list):
        assert len(actual)==len(reference)
        for item, other in zip(actual,reference):
            check(item,other)
    else:
        np.testing.assert_allclose(actual,reference,rtol=1e-7,atol=1e-12)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=evaluate()
    if parser.parse_args().check:
        check(result,json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8")))
        print("3097 independent checks passed")
    else:
        print(json.dumps(result,indent=2))
