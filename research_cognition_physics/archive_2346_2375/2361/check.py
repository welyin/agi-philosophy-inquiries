"""Use original triplet exchanges twice: generate a register, then test it relationally."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(3)
SINGLET = I.reshape(-1)/np.sqrt(3)


def tensor_basis():
    basis = [np.diag([1,-1,0])/np.sqrt(2),np.diag([1,1,-2])/np.sqrt(6)]
    for i,j in ((0,1),(1,2),(2,0)):
        t = np.zeros((3,3))
        t[i,j] = t[j,i] = 1/np.sqrt(2)
        basis.append(t)
    return np.array(basis)


def exchange_matrices(count, first, second):
    h = np.zeros((3**count,3**count), dtype=complex)
    for a in range(3):
        spin = np.zeros((3,3), dtype=complex)
        i,j = (a+1)%3,(a+2)%3
        spin[i,j], spin[j,i] = -1j,1j
        term = np.array([[1.]])
        for k in range(count):
            term = np.kron(term, spin if k in (first,second) else I)
        h += term
    return h


def propagator(h, t):
    e,u = np.linalg.eigh(h)
    return (u*np.exp(-1j*e*t)) @ u.conj().T


def phase_for_population(R, state, target):
    a,b = R[1]*state
    cosine = (target-abs(a)**2-abs(b)**2)/(2*abs(a*b))
    assert -1 < cosine < 1
    return np.arccos(cosine)-np.angle(b*a.conjugate())


def predictions():
    spec = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    source = json.loads((HERE/spec["original_exchange"]).read_text(encoding="utf8"))
    shell = json.loads((HERE/spec["original_clock_response"]).read_text(encoding="utf8"))
    t, middle, _ = source["pulse_times_Jt_over_hbar"]
    # Slots A B C. Restore the inter-sector phase of the actual dilation.
    X, Z = exchange_matrices(3,0,1),exchange_matrices(3,1,2)
    R = propagator(2*X+Z,t)
    V = R @ propagator(Z,middle) @ R @ np.kron(I,SINGLET[:,None])
    tensor = tensor_basis()
    regs = np.vstack((SINGLET,tensor.reshape(5,9)))
    kraus = np.einsum("ib,abj->iaj",regs,V.reshape(3,9,3))
    c0 = np.trace(kraus[0])/3
    c2 = np.vdot(tensor[0],kraus[1])
    assert np.max(abs(kraus[1:]-c2*tensor)) < 1e-8
    assert np.max(abs(kraus[0]-c0*I)) < 1e-8
    # Slots B C P Q. Enforce total spin zero only by the final two singlet tests.
    z = exchange_matrices(4,0,1)
    r = propagator(2*exchange_matrices(4,2,0)+z,np.pi/np.sqrt(7))
    s0 = np.kron(SINGLET,SINGLET)
    s2 = sum(np.kron(v,v) for v in tensor.reshape(5,9))/np.sqrt(5)
    basis = np.column_stack([s0,s2])
    reduced = basis.T @ r @ basis
    assert np.max(abs(r@basis-basis@reduced)) < 1e-12
    flip = abs(reduced[1,0])**2
    v = reduced[:,0]
    angle1 = phase_for_population(reduced,v,1-flip)
    v = reduced @ (v*[1,np.exp(1j*angle1)])
    angle2 = phase_for_population(reduced,v,25/27)
    v = reduced @ (v*[1,np.exp(1j*angle2)])
    angle3 = np.angle(c2/c0)-np.angle(v[1]/v[0])
    angles = [angle1,angle2,angle3]
    tphase = [(-a)%(2*np.pi)/3 for a in angles]
    w = r @ s0
    for i,duration in enumerate(tphase):
        w = propagator(z,duration) @ w
        if i != 2:
            w = r @ w
    desired = np.sqrt(2/27)*s0+5/np.sqrt(27)*np.exp(1j*np.angle(c2/c0))*s2
    assert abs(abs(np.vdot(w,desired))-1)<1e-12
    # Implement the actual readout in forward positive time, not a signed adjoint.
    backtimes = [(-d)%(2*np.pi/3) for d in reversed(tphase)]
    row = s0.conj().copy()
    for d in tphase[:2]:
        row = row @ r @ propagator(z,(-d)%(2*np.pi/3))
    row = row @ r @ propagator(z,backtimes[0])
    assert abs(abs(row@w)-1)<1e-12
    # Contract the learned measurement with the original isometry using real
    # line programs of several orientations. Compare success on unknown complex inputs.
    for direction in ([1,0,0],[0,1,1],[2,-3,5],[-2,4,1]):
        u = np.array(direction)/np.linalg.norm(direction)
        effect_row = row.reshape(9,9) @ np.kron(u,u)
        k = np.einsum("b,abj->aj",effect_row,V.reshape(3,9,3))
        proj = np.outer(u,u)
        assert np.max(abs(k-np.trace(k)*proj))<2e-8
        assert abs(abs(np.trace(k))**2-2/27)<1e-8
    # Exact branch weights for three relative source preparations. All have
    # identical one-body states when the whole pair is rotated uniformly.
    pay = F(spec["original_payment_fraction"])
    dist = shell["active_branch"]["D_clock_squared"]
    rows = {}
    for name, overlap in (("aligned",F(1)),("orthogonal",F(0)),("independent",F(1,3))):
        p = F(2,27)*overlap
        rows[name] = {"fraction_given_ready":str(p),"fraction_if_all_paid_are_ready":str(pay*p),
                      "center_clock_squared_shift_magnitude_if_all_paid_are_ready":float(f"{float(pay*p)*dist['center']:.10g}")}
    return {"round":2361,"original_singlet_coupling_magnitudes_squared":[round(abs(c0)**2,10),round(abs(c2)**2,10)],
            "relative_phases_forward_dwell_Jt_over_hbar":[round(float(d),8) for d in tphase],
            "readout_reverse_phase_dwell_Jt_over_hbar":[round(float(d),8) for d in backtimes],
            "universal_effect_maximum":"4/27","successful_business_weight":"2/27",
            "ready_and_raw_examples":rows,"external_clock_shift":dist["exterior"]}


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check", action="store_true")
    out = HERE/"results.json"
    raw = (json.dumps(predictions(),indent=2)+"\n").encode()
    if arg.parse_args().check:
        if out.read_bytes()!=raw:
            raise SystemExit("2361 mismatch")
    else:
        with out.open("xb") as f:
            f.write(raw)
    print("2361 relational exchange and return-cost verified")
