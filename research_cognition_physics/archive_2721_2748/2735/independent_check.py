"""Independent complex-state check of the three-source audit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TOL = 3e-12
ID = np.eye(3,dtype=complex)


def rates(frame,angle):
    v1,v2,v3 = frame.T
    p2 = np.outer(v2,v2.conjugate())
    acted = (ID+(np.exp(-1j*angle)-1)*p2)@v3
    return np.array([abs(np.vdot(v1,v2))**2,abs(np.vdot(v2,v3))**2,
                     abs(np.vdot(v3,v1))**2,abs(np.vdot(v1,acted))**2])


def from_rates(r):
    a,b,c,d = r
    return 1-a-b-c/2+2*a*b-d/2


def closure(frame):
    basis = []
    def include(a):
        vec = np.concatenate([a.real.ravel(),a.imag.ravel()])
        for v in basis:
            vec -= np.dot(v,vec)*v
        norm = np.linalg.norm(vec)
        if norm>1e-9:
            basis.append(vec/norm)
            return True
        return False
    def matrix(v):
        return (v[:9]+1j*v[9:]).reshape(3,3)
    for column in frame.T:
        include(1j*np.outer(column,column.conj()))
    i = 0
    while i<len(basis):
        a = matrix(basis[i])
        for j in range(i):
            b = matrix(basis[j])
            include(a@b-b@a)
        i += 1
    return len(basis)


def random_unitary(rng):
    mat = rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
    q,r = np.linalg.qr(mat)
    return q * (r.diagonal()/abs(r.diagonal()))


def run():
    rng = np.random.default_rng(273501)
    phase_grid = np.pi/2
    frame = np.array([[1.,1.,1.],[0.,1.,1j],[0.,0.,1.]],complex)
    frame /= np.linalg.norm(frame,axis=0)
    conjugate = frame.conj()
    assert np.allclose(rates(frame,np.pi),rates(conjugate,np.pi),atol=TOL)
    assert abs(from_rates(rates(frame,np.pi))-1/6) < TOL
    handed = [rates(v,phase_grid)[-1] for v in [frame,conjugate]]
    assert np.allclose(handed,[2/3,0],atol=TOL)
    plane = np.array([[1,0.5,0.5],[0,np.sqrt(3)/2,-np.sqrt(3)/2],[0,0,0]],complex)
    full = plane.copy()
    full[:,2] = [0.5,1/(2*np.sqrt(3)),np.sqrt(2/3)]
    assert [closure(v) for v in [plane,full,frame]]==[4,9,9]
    omega = np.eye(3).ravel()/np.sqrt(3)
    for _ in range(60):
        cols = rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
        cols /= np.linalg.norm(cols,axis=0)
        direct = np.linalg.det(cols.conj().T@cols).real
        r = rates(cols,np.pi)
        assert abs(direct-from_rates(r)) < TOL
        delta = 0.012
        shifted = np.clip(r+delta*rng.uniform(-1,1,size=4),0,1)
        assert abs(direct-from_rates(shifted)) <= 3*delta+TOL
        transformed = random_unitary(rng) @ cols @ np.diag(np.exp(1j*rng.uniform(-3,3,3)))
        assert np.allclose(r,rates(transformed,np.pi),atol=TOL)
        assert closure(cols)==9
        u,c = random_unitary(rng),random_unitary(rng)
        p = abs(np.vdot(omega,np.kron(u,c)@omega))**2
        overlap = np.trace(u.T@c)
        dist = np.linalg.norm(c-np.exp(1j*np.angle(overlap))*u.conj(),"fro")
        assert abs(np.sqrt(6*(1-np.sqrt(p)))-dist) < TOL
    return {"round":2735,"random_complex_frames_and_partner_gates":60,
            "real_lie_dimensions_plane_full_complex":[4,9,9],
            "conjugate_examples_equal_half_turn_determinant":round(1/6,9),
            "quarter_turn_first_site_probabilities":[round(float(x),9) for x in handed]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    options = ap.parse_args()
    data = (json.dumps(run(),indent=2)+"\n").encode()
    p = HERE/"independent_results.json"
    if options.check:
        assert p.read_bytes()==data
    else:
        with p.open("xb") as dest:
            dest.write(data)
    print("2735 independent verified",hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
