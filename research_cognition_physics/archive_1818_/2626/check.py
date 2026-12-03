"""Transport and backreaction from one finite relation state on each oriented edge."""
import argparse
import hashlib
import importlib.util
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np


def spin_matrices(root, spec):
    parent=root.parent/"2622"/"check.py"
    loader=importlib.util.spec_from_file_location("marked_six_body", parent)
    module=importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    full=np.linalg.qr(module.pair_columns(6).astype(float))[0]
    def on_port(i,j):
        order=list(range(6))
        order[i],order[j]=order[j],order[i]
        return full.T@full[module.wire_map(order)]
    eig,axes=np.linalg.eigh(on_port(0,1))
    axes=axes[:,np.argsort(eig)[::-1]]
    assert np.allclose(axes.T@on_port(0,1)@axes, np.diag([1,1,1,-1,-1]))
    return [axes.T@on_port(*pair)@axes for pair in spec["local_wire_exchanges"]]


def random_frame(rng, dims):
    out=np.zeros((sum(dims),sum(dims)),dtype=complex)
    offset=0
    for d in dims:
        x=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
        q,_=np.linalg.qr(x)
        out[offset:offset+d,offset:offset+d]=q
        offset+=d
    return out


def receive(input_with_partner, packet, test):
    # Input (x, partner); packet (tail-dual, head); analyzer (x, tail-dual).
    return np.einsum("ir,kj,ik->jr",input_with_partner,packet,test.conj())


def run(root,spec):
    t,s=map(F,spec["per_address_probabilities"])
    a,b=spec["block_sizes"]
    weights=np.array([float(t)]*a+[float(s)]*b)
    rho=np.diag(weights)
    d=a+b
    D=np.diag(np.sqrt(weights))
    q=1/(a/t+b/s)
    q2=min(t/a,s/b)
    single=np.diag(np.sqrt(float(q)/weights))
    plus=np.diag(np.sqrt(float(q2/2)/weights))
    z=np.diag([1]*a+[-1]*b)
    tests=[plus,plus@z]
    spent=sum(np.outer(k.ravel(),k.ravel().conj()) for k in tests)
    assert np.max(np.linalg.eigvalsh(spent)) < 1+1e-12
    assert abs(np.linalg.norm(single)-1)<1e-12
    rng=np.random.default_rng(spec["seed"])
    data=rng.normal(size=(d,4))+1j*rng.normal(size=(d,4))
    data/=np.linalg.norm(data)
    g=random_frame(rng,(a,b))
    packet=D@g.T
    expected=g@data
    assert np.linalg.norm(receive(data,packet,single)-np.sqrt(float(q))*expected)<1e-12
    for test,correction in zip(tests,[np.eye(d),z]):
        actual=correction@receive(data,packet,test)
        assert np.linalg.norm(actual-np.sqrt(float(q2/2))*expected)<1e-12
    # Same mean time, same per-edge occupation flags, different path ordering.
    A,B=spin_matrices(root,spec)
    U,V=B@A,A@B
    overlap=np.trace(rho@V.conj().T@U).real
    assert abs(overlap+1/14)<1e-12
    assert abs(np.trace((V.T@U)[:a,:a]))<1e-12
    assert abs(np.trace((V.T@U)[a:,a:])+1)<1e-12
    h={v:random_frame(rng,(a,b)) for v in "xyz"}
    links={"xy":A,"yx":np.eye(d),"xz":B,"zx":np.eye(d)}
    transformed={k:h[k[1]]@u@h[k[0]].conj().T for k,u in links.items()}
    def itinerary(keys):
        out=np.eye(d)
        for k in keys:
            out=transformed[k]@out
        return out
    path1,path2=spec["loops"]
    u=itinerary(path1+path2); v=itinerary(path2+path1)
    new_rho=h["x"]@rho@h["x"].conj().T
    assert abs(np.trace(new_rho@v.conj().T@u)-overlap)<1e-12
    # A finite neutral relay visits both ports. The fusion-dark subspace at x is uncoupled.
    rate=spec["neutral_relay_coupling"]
    J=rate*np.sqrt(np.arange(1,4)*np.arange(3,0,-1))
    h4=np.diag(J,1)+np.diag(J,-1)
    e,w=np.linalg.eigh(h4)
    evolution=(w*np.exp(-1j*math.pi*e/(2*rate)))@w.T
    assert np.linalg.norm(evolution[:,0]-1j*np.eye(4)[:,-1])<1e-12
    # Rank-one orientation-program matrix units act on an occupied finite bond.
    dim=1+d*d
    def empty_link(i,j):
        out=np.zeros((dim,dim))
        out[0,1+i*d+j]=1
        return out
    T,S=empty_link(0,1),empty_link(2,1)
    assert np.linalg.norm(T@S.T-S.T@T)==1
    total=q2**4
    return {"one_outcome_best_per_edge":str(q),
            "two_correctable_outcomes_best_per_edge":str(q2),
            "one_edge_source_consumed_on_forward_success":True,
            "largest_allowed_invariant_test_Gram_eigenvalues":[str(q2*a/t),str(q2*b/s)],
            "four_link_success_two_outcomes":str(total),
            "order_overlap_given_all_receipts":"-1/14",
            "positive_control_port_per_start":str(total*F(13,28)),
            "negative_control_port_per_start":str(total*F(15,28)),
            "four_link_single_outcome_probability":str(q**4),
            "four_step_relay_transition_probability":round(abs(evolution[-1,0])**2,12),
            "source_and_analyzer_differing_frame_check":"passed",
            "matter_trace_on_three_and_two_dimensional_sectors":[0,-1]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    data=run(root,json.loads((root/"inputs.json").read_text(encoding="utf-8")))
    outfile=root/"results.json"
    if args.check:
        assert data==json.loads(outfile.read_text(encoding="utf-8"))
    else:
        outfile.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
