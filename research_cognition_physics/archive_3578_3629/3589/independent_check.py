"""Separable finite-period media: exact triplets and a local transverse transfer."""
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUTPUT="independent_results.json"


def deriv(g,twist):
    b=np.diag(-np.array(g,dtype=complex))
    for j,v in enumerate(g):
        b[j,(j+1)%len(g)]+=v*(np.exp(1j*twist) if j==len(g)-1 else 1.)
    return b


def compute(_cfg):
    ws=[[.7,1.13,.81],[.65,1.12],[.83,.69]]
    twists=[.64,-.86,.27]
    mats=[deriv(g,q) for g,q in zip(ws,twists)]
    shape=[len(x) for x in ws]
    size=np.prod(shape)
    ds=[]
    for i in range(3):
        factors=[mats[j] if j==i else np.eye(shape[j]) for j in range(3)]
        ds.append(np.kron(np.kron(factors[0],factors[1]),factors[2]))
    x,y,z=ds
    zero=np.zeros_like(x)
    b=np.vstack(ds)
    c=np.block([[zero,-z,y],[z,zero,-x],[-y,x,zero]])
    assert np.linalg.norm(c@b)<1e-12
    node=b.conj().T@b
    edge=b@b.conj().T+c.conj().T@c
    v=np.linalg.eigvalsh(node)
    ve=np.linalg.eigvalsh(edge)
    err=np.max(abs(ve-np.repeat(v,3)))
    assert err<1e-12
    # Normal incidence, uniform in y,z. A local y-edge excitation and node excitation
    # see the identical 1D operator at every time, including internal reflections.
    a=deriv(ws[0]*4,0)
    h=a.conj().T@a
    eig,basis=np.linalg.eigh(h)
    inj=np.zeros(len(h))
    inj[0]=1.
    response=basis @ (np.cos(2.4*np.sqrt(np.maximum(eig,0)))*(basis.conj().T@inj))
    return dict(node_bands=v.tolist(),edge_triplet_max_error=err,
                largest_face_node_two_step_norm=np.linalg.norm(c@b),
                matching_node_and_transverse_return_at_2_4=response[0].real,
                matching_two_cells_away_at_2_4=response[2].real)

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
