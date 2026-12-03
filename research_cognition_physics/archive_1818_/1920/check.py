"""Predict charged route readouts using neutral SWAPs and one oriented three-sample cycle."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PAULI = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])


def projectors(vectors):
    return {k:(np.eye(2)+np.tensordot(v,PAULI,axes=1))/2 for k,v in vectors.items()}


def circuit(operators, route, flip=False):
    selected = [np.eye(2)-operators[k] if flip else operators[k] for k in route]
    # The carrier starts and ends on the one-dimensional A line.
    transfer = selected[0]
    for projector in selected[1:]:
        transfer = projector @ transfer
    return np.trace(transfer)


def predicted(vectors, routes):
    P = projectors(vectors)
    names = ("A","B","C")
    dots = {k:np.array([2*np.trace(P[a]@pk).real-1 for a in names]) for k,pk in P.items()}
    gram = np.stack([dots[k] for k in names], axis=1)
    orient = 4*np.trace(P["A"]@P["B"]@P["C"]).imag
    assert math.isclose(orient**2,np.linalg.det(gram),rel_tol=1e-10)
    xyz = {k:np.linalg.solve(gram,d) for k,d in dots.items()}
    def triangle(i,j,k):
        pairs = sum(xyz[a]@dots[b] for a,b in ((i,j),(j,k),(k,i)))
        triple = orient*np.linalg.det(np.column_stack([xyz[a] for a in (i,j,k)]))
        return (1+pairs+1j*triple)/4
    amps = []
    for a,b,d,end in routes:
        assert a == end
        t = triangle(a,d,b)
        assert np.isclose(t,circuit(P,(a,b,d,a)))
        assert np.isclose(t.conjugate(),circuit(P,(a,b,d,a),flip=True))
        amps.append(t)
    return amps, orient


def pair(z):
    return [round(float(z.real),10),round(float(z.imag),10)]


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    vectors={k:np.array(v) for k,v in cfg["calibrated_neutral_reference_bloch_vectors"].items()}
    routes=cfg["paths"]
    (a,b), orient=predicted(vectors,routes)
    cross=a*b.conjugate()
    assert np.isclose(cross,(15-5j)/72)
    mirrored={k:v*[1,-1,1] for k,v in vectors.items()}
    (a2,b2), mirror_orient=predicted(mirrored,routes)
    assert np.isclose(a2*b2.conjugate(),cross.conjugate())
    assert np.isclose(orient,-mirror_orient)
    rng=np.random.default_rng(1920)
    for _ in range(20):
        vs=rng.normal(size=(4,3))
        vs/=np.linalg.norm(vs,axis=1)[:,None]
        predicted(dict(zip(vectors,vs)),routes)
    plus=(a+b)/2
    minus=(a-b)/2
    # A real path port acts diagonally, with equal singular values, also on entangled inputs.
    joint=np.array([1,1j,3,-2j],complex)/math.sqrt(15)
    gate=np.diag([plus,plus.conjugate()])
    undone=(gate.conj().T/abs(plus))@gate
    assert np.allclose(np.kron(undone,np.eye(2))@joint,abs(plus)*joint)
    eps=math.sqrt(5)*cfg["anchor_dot_error_for_D"]/4
    return {"route_amplitudes":[pair(a),pair(b)],"cross":pair(cross),
            "two_real_ports_per_ready_trial":[round(float(abs(port)**2),10) for port in (plus,minus)],
            "plus_charge_quadrature_ports":[round(abs((a+1j*b)/2)**2,10),round(abs((a-1j*b)/2)**2,10)],
            "geometric_relative_phase_rad":round(float(np.angle(cross)),10),
            "cross_modulus_error_bound":round((abs(a)+abs(b))*eps+eps*eps,10),
            "mirror_keeps_both_real_ports":bool(np.allclose(
                [abs(plus),abs(minus)], [abs((a2+b2)/2),abs((a2-b2)/2)])),
            "oriented_anchor_triple":orient}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    wire=json.dumps(run(),indent=2)+"\n"
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert json.loads(wire)==json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(wire,encoding="utf8")
    print("1920 main",hashlib.sha256(wire.encode()).hexdigest()[:12])
