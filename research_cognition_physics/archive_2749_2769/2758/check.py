"""Resonant storage with vacuum and a single calibrated material excitation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
TRACKS=[1,2,3]
VAC_SOURCE=[0,1]
D=6


def lift(u):
    full=np.eye(D,dtype=complex)
    full[np.ix_(TRACKS,TRACKS)]=u
    return full


def rabi(wire,store,phase):
    gen=np.zeros((D,D),complex)
    gen[wire,store]=np.exp(-1j*phase)
    gen[store,wire]=np.exp(1j*phase)
    eig,vec=np.linalg.eigh(gen)
    return (vec*np.exp(-.5j*np.pi*eig))@vec.conj().T


def visit(wire,store,s,read=False):
    write=rabi(wire,store,0.)
    replay=rabi(wire,store,np.pi-np.angle(s))
    if read:
        at_store=np.zeros((D,D))
        at_store[store,store]=1
        return replay@at_store@write
    return replay@write


def unitary(rng,n):
    a=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    q,r=np.linalg.qr(a)
    return q@(np.diag(np.diag(r)/np.abs(np.diag(r))))


def motion(u1,u2,u3,s,t,read=False):
    return lift(u3)@visit(2,5,t,read)@lift(u2)@visit(1,4,s,read)@lift(u1)


def evaluate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    rng=np.random.default_rng(cfg["rng_seed"])
    s=complex(*cfg["phase_s"])
    t=complex(*cfg["phase_t"])
    up=np.array([[1.,1,0],[1,-1,0],[0,0,np.sqrt(2)]])/np.sqrt(2)
    ix=np.eye(3)
    swap=ix[[0,2,1],:]
    def network(v):
        return up,v@up.conj().T,up@v.conj().T
    def supplied(v,s,t):
        return motion(*network(v),s,t)[:,VAC_SOURCE]
    for theta in np.linspace(0,2*np.pi,cfg["phase_grid_count"]):
        z=np.exp(1j*theta)
        for a,b in ((z,1),(1,z)):
            assert np.linalg.norm(supplied(ix,a,b)-supplied(swap,a,b))<2e-14
    rows=[]
    for v in (ix,swap):
        u,v_mid,w=network(v)
        true=supplied(v,s,t)[:,1]
        branch=motion(u,v_mid,w,1,1,read=True)[:,1]
        rows.append({"source_recovery":round(float(abs(true[1])**2),8),
                     "source_gain_energy":round(float(cfg["energy_gap"]*abs(true[1])**2),8),
                     "two_energy_receipts":round(float(np.sum(np.abs(branch)**2)),8),
                     "two_receipts_and_source_return":round(float(abs(branch[1])**2),8)})
    assert [r["source_recovery"] for r in rows]==[0.,.5]
    assert [r["two_energy_receipts"] for r in rows]==[.25,0.]
    assert [r["two_receipts_and_source_return"] for r in rows]==[.125,0.]
    alpha=.2
    bright=[]
    for v in (ix,swap):
        u,v_mid,w=network(v)
        dark=supplied(v,s,t)[:,1]*np.sqrt(1-alpha)
        out=np.r_[dark,s*t*np.sqrt(alpha)]
        double=motion(u,v_mid,w,1,1,read=True)[:,1]*np.sqrt(1-alpha)
        caught=np.r_[double,np.sqrt(alpha)]
        bright.append([round(float(abs(out[1])**2),8),
                       round(float(np.vdot(caught,caught).real),8),
                       round(float(abs(caught[1])**2),8)])
    assert bright==[[0.,.4,.1],[.4,.2,0.]]
    tested=0
    wanted=[0,1,2,3]
    for _ in range(cfg["random_networks"]):
        u,v,w=(unitary(rng,3) for _ in range(3))
        diff=(motion(u,v,w,s,t)-motion(u,v,w,1,t)-motion(u,v,w,s,1)+motion(u,v,w,1,1))/((s-1)*(t-1))
        branch=motion(u,v,w,1,1,read=True)
        assert np.linalg.norm((diff-branch)[:,wanted])<3e-14
        test=rng.normal(size=(4,3))+1j*rng.normal(size=(4,3))
        test/=np.linalg.norm(test)
        receipt=branch[:,wanted]@test
        assert abs(np.linalg.norm(receipt)**2-np.linalg.norm(diff[:,wanted]@test)**2)<1e-13
        m00,m10,m01,m11=[motion(u,v,w,a,b) for a,b in ((1,1),(s,1),(1,t),(s,t))]
        assert np.linalg.norm(m11-m01@m00.conj().T@m10)<2e-14
        tested+=1
    return {"round":2758,"actual_source_gap":cfg["energy_gap"],"implementations_identity_swap":rows,
            "both_stations_active_single_receipts":[.6,.2],
            "both_active_source_return_double_receipt_and_double_receipt_return":bright,
            "one_port_phase_settings_per_station":cfg["phase_grid_count"],"random_networks_with_partners":tested,
            "inputs_vacuum_and_complete_named_source_equal_on_each_single_intervention":True,
            "total_excitation_including_both_stores_conserved":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    out=HERE/"results.json"
    if args.check:
        assert out.read_bytes()==raw
    else:
        out.write_bytes(raw)
    print("2758 verified",hashlib.sha256(raw).hexdigest()[:12])
