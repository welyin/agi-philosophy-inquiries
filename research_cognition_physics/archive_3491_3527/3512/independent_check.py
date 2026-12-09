"""Spin-selective Bragg poles of a static, zero-net-flux Wilson transfer matrix."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent


def zero_pole(m,k):
    b = 1+m+1-np.cos(k)
    return np.arccosh(1+((b-1)**2+np.sin(k)**2)/(2*b))


def weak_coeff(m,c,q):
    p = np.sin(q/2)
    e = zero_pole(m,q/2)
    b = 1+m+1-np.cos(q/2)-np.exp(-e)
    n = np.exp(e)+np.exp(-e)*(p/b)**2
    return (p/b+c*np.sin(q)/4*(1-(p/b)**2))/n


def transfer_from(b_up,b_down,d):
    bi = np.linalg.inv(b_down)
    return np.block([[b_up+d.conj().T@bi@d,1j*d.conj().T@bi],[-1j*bi@d,bi]])


def pure_gradient(m,L):
    n = L//2
    q = 4*np.pi/L
    xs = np.arange(n)
    gauge_phase = .28*np.sin(q*xs)
    shift = np.roll(np.eye(n,dtype=complex),-1,axis=0)
    shift[-1,0] = -1
    static = []
    for phi in (np.zeros(n),gauge_phase):
        t = np.exp(1j*(phi-np.roll(phi,-1)))[:,None]*shift
        b = (2+m)*np.eye(n)-(t+t.conj().T)/2
        d = (t-t.conj().T)/(2j)
        static.append(np.linalg.eigvalsh(transfer_from(b,b,d)))
    assert np.max(abs(static[0]-static[1]))<1e-12
    return float(np.log(static[1][n])),bool(abs(static[1][n]-static[1][n+1])<1e-12)


def direct(m,c,L,a,spin):
    q = 4*np.pi/L
    n = L//2
    xs = np.arange(n)
    shift = np.roll(np.eye(n),-1,axis=0)
    shift[-1,0] = -1     # translation by half the full periodic box has eigenvalue -1
    px = (shift-shift.T)/(2j)
    cx = (shift+shift.T)/2
    phase = a*np.sin(q*xs)
    forward_face = np.sin(np.roll(phase,-1)-phase)
    clover = (forward_face+np.roll(forward_face,1))/2
    b = np.diag(3+m-np.cos(phase))-cx
    b_up = b-np.diag(spin*c*clover/2)
    b_down = b+np.diag(spin*c*clover/2)
    d = px-1j*spin*np.diag(np.sin(phase))
    assert min(np.linalg.eigvalsh(b_down))>0 and min(np.linalg.eigvalsh(b_up))>0
    transfer = transfer_from(b_up,b_down,d)
    vals,u = np.linalg.eigh(transfer)
    assert min(vals)>0
    idx = np.flatnonzero(vals>1+1e-9)[:3]
    even = np.cos(q*xs/2)
    odd = np.sin(q*xs/2)
    poles = {}
    for i in idx[:2]:
        lam,upper = vals[i],u[:n,i]
        overlap = np.abs(np.array([even@upper,odd@upper]))**2
        tag = ["even","odd"][int(np.argmax(overlap))]
        assert min(overlap)<1e-13*max(overlap)
        residue = max(overlap)/(n/2)/np.vdot(upper,upper).real
        poles[tag] = [np.log(lam),residue]
        # Check the original nonlinearly energy-dependent pole equation, without taking log T.
        cross = np.linalg.solve(b_down-np.eye(n)/lam,d@upper)
        assert np.linalg.norm((b_up-lam*np.eye(n))@upper+d.conj().T@cross)<1e-9
    return (poles["even"][0],poles["odd"][0],min(v[1] for v in poles.values()),
            np.log(vals[idx[2]])-max(v[0] for v in poles.values()))


def compute():
    soft = []
    beats = []
    for m in (.25,.8):
        invkin = 2/(m*(2+m))+1/(1+m)
        for c in (0,1):
            expected = 2/(m*(2+m))+c/(1+m)
            rows = []
            for L in (32,64,128):
                q = 4*np.pi/L
                amp = .0002
                eo,oo,_,_ = direct(m,c,L,amp,1)
                ei,oi,_,_ = direct(m,c,L,-amp,1)
                normalized = ((oo-eo)-(oi-ei))/(amp*np.sin(q))
                exact = 4*weak_coeff(m,c,q)/np.sin(q)
                assert abs(normalized-exact)<1.5e-5
                rows.append(dict(L=L,q=q,inverse_magnetic_at_q=exact,finite_amplitude=normalized))
            soft.append(dict(m0=m,c_B=c,inverse_magnetic_soft=expected,points=rows))
            L = 64
            q = 4*np.pi/L
            amp = .015
            hold = 2.6*np.pi/(invkin*amp*np.sin(q))
            for spin in (-1,1):
                even,odd,weight,isolated = direct(m,c,L,amp,spin)
                diff = odd-even
                beats.append(dict(m0=m,c_B=c,spin=spin,periodic_L=L,A=amp,hold=hold,
                                  even=even,odd=odd,odd_minus_even=diff,
                                  analyzer_difference=np.sin(diff*hold),
                                  min_upper_shape_overlap=weight,next_gap=isolated))
    grad = [pure_gradient(m,64) for m in (.25,.8)]
    return dict(soft=soft,static_source_beats=beats,
                pure_gradient_control=[dict(m0=m,positive_E=e,degeneracy_preserved=d)
                                       for m,(e,d) in zip((.25,.8),grad)])


def equal(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,abs_tol=1e-9,rel_tol=3e-8)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out = compute()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert equal(out,json.loads(path.read_bytes()))
        print("3512 independent OK: static positive transfer, spin-tagged Bragg poles and timed analyzer")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
