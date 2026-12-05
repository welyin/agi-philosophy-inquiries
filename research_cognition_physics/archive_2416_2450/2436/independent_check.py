"""Two local Ramsey pulses acting on each original single-quantum mechanical mode."""
import argparse
from hashlib import sha256
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0.,1.],[1.,0.]])
Y = np.array([[0.,-1j],[1j,0.]])


def overlap(m, n, z):
    element = ((1.,-z.conjugate()), (z,1-abs(z)**2))[m][n]
    return np.exp(-abs(z)**2/2)*element


def local_map(a, b, angle=pi/2):
    branches = []
    for t in (-1, 1):
        for s in (-1, 1):
            alpha, beta = -1j*a*s, -1j*b*t*np.exp(1j*angle)
            v = ((I+t*Y) @ (I+s*X))[:,0]/4
            v = np.exp(1j*np.imag(beta*alpha.conjugate()))*v
            branches.append((beta+alpha, v))
    cells = {}
    for n in (0,1):
        for m in (0,1):
            out = np.zeros((2,2),complex)
            for zi, vi in branches:
                for zj, vj in branches:
                    gram = np.exp(1j*np.imag(zj.conjugate()*zi))*overlap(m,n,zi-zj)
                    out += np.outer(vi,vj.conjugate())*gram
            assert abs(np.trace(out)-int(n==m))<1e-13
            cells[n,m] = out
    return cells


def flags(r, a, b, angle=pi/2):
    E = local_map(a,b,angle)
    pop = np.kron(E[1,1],E[0,0])
    cross = np.kron(E[1,0],E[0,1])
    rho = (pop+np.kron(E[0,0],E[1,1])+r*(cross+cross.conj().T))/2
    assert min(np.linalg.eigvalsh(rho))>=-2e-14
    return rho


def transposed(rho):
    return rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)


def certify(rho):
    eig, vec = np.linalg.eigh(transposed(rho))
    witness = transposed(np.outer(vec[:,0],vec[:,0].conj()))
    w = np.linalg.eigvalsh(witness)
    assert abs(np.trace(witness@rho)-eig[0])<3e-13
    return {"pop_00":rho[0,0].real, "pop_11":rho[3,3].real,
            "coherence_01_10":rho[1,2].real, "least_PT":eig[0],
            "witness_range":w[-1]-w[0],
            "certified_trace_distance_budget":max(0.,-eig[0])/(w[-1]-w[0]),
            "max_white_noise_fraction":max(0.,-eig[0])/(.25+max(0.,-eig[0]))}


def readout(r, a, b):
    row = certify(flags(r,a,b))
    return {k:round(float(x),10)+0.0 for k,x in row.items()}


def run():
    rows = {str(r):readout(r,.30,.30) for r in (.875,-.625,0.)}
    for r in (.875,-.625):
        assert rows[str(r)]["least_PT"]<-.001
        assert certify(flags(r,.30,0))["least_PT"]>=-1e-13
        assert certify(flags(r,.30,.30,0))["least_PT"]>=-1e-13
    zero = flags(0,.3,.3)
    unit = flags(1,.3,.3)
    required = sqrt(zero[0,0].real*zero[3,3].real)/abs(unit[1,2])
    assert abs(certify(flags(required,.3,.3))["least_PT"])<1e-12
    weak = flags(.875,.001,.001)
    assert abs(weak[1,2].real/(2*.001**2)-.875)<2e-5
    return {"readout_contract":{"a":.30,"b":.30,"mechanical_phase_radians_over_pi":.5,
                                "old_relative_source_overlap":[.875,-.625]},
            "two_local_flags_per_start":rows,
            "minimum_abs_r_from_00_11_PT_minor":round(float(required),10),
            "weak_coupling_coherence_over_two_a_squared_r_0p875":round(float(weak[1,2].real/2e-6),10)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    blob=(json.dumps(run(),indent=2,ensure_ascii=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check or path.exists():
        assert path.read_bytes()==blob
    else:
        path.write_bytes(blob)
    print("2436 independent",sha256(blob).hexdigest()[:12])
