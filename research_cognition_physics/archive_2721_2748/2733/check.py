"""Finite autonomous switch, endpoint energy measurements and physical port flow."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
TOL = 3e-11


def gate(h, t):
    w, v = np.linalg.eigh(h)
    return (v*np.exp(-1j*w*t)) @ v.conj().T


def mean(rho, observable):
    return float(np.dot(rho.diagonal().real, observable))


def rounded(x):
    return round(float(x), 9)


def run():
    d = S["levels"]
    omega = S["omega"]
    lam = 4*np.sqrt(2)*omega
    time = np.pi/omega
    angle = lam*time/2
    step, ea = S["gap_step"], S["gap_a"]
    q,x = S["q"],S["x"]
    z = S["clock_modulus"]*np.exp(1j*S["clock_phase"])
    pair = np.diag([1-2*q+x,q-x,q-x,x]).astype(complex)
    pair[1,2] = z
    pair[2,1] = z.conjugate()
    j = np.arange(d)
    vector = np.sin(np.pi*(j+1)/(d+1))*np.exp(1j*j*S["battery_phase"])
    vector /= np.linalg.norm(vector)
    pure = np.outer(vector,vector.conj())
    assert abs(abs(np.diag(pure,1).sum())-np.cos(np.pi/(d+1))) < TOL
    sigma = (1-S["boundary_mixture"])*pure
    sigma[0,0] += S["boundary_mixture"]
    c = np.diag(sigma,1).sum()
    source = np.kron(pair,sigma)
    a = np.repeat([0,0,1,1],d)
    b = np.repeat([0,1,0,1],d)
    w = np.tile(j,4)
    number, credit = a+b,b+w
    h0 = ea*number+step*credit
    mask = (number[:,None] == number) & (credit[:,None] == credit)
    total_read = mask*source
    level_read = source*(w[:,None] == w)
    sys_dim = len(w)
    prepared = np.diag([1.,0.])
    ready_on = np.diag([0.,1.])
    clock_x = np.array([[0.,1.],[1.,0.]])
    clock_h = np.kron(omega*clock_x,np.eye(sys_dim))
    gap_b = ea+step
    rows = []
    raw = []
    for index in S["programs"]:
        chi = index*np.pi/2
        contact = np.zeros((sys_dim,sys_dim),complex)
        for n in range(1,d):
            contact[d+n-1,2*d+n] = np.exp(1j*chi)
            contact[2*d+n,d+n-1] = np.exp(-1j*chi)
        cond = np.kron(ready_on,lam*contact)
        h = np.kron(np.eye(2),np.diag(h0))+clock_h+cond
        u = gate(h,time)
        expected = -np.kron(np.eye(2),gate(np.diag(h0),time) @ gate(contact,angle))
        assert np.linalg.norm(u-expected,ord=2) < TOL
        on = gate(h,time/2)[:, :sys_dim]
        on_chance = np.trace(on[sys_dim:]@source@on[sys_dim:].conj().T).real
        assert on_chance > 0.01
        assert np.linalg.norm(cond @ np.kron(prepared,np.eye(sys_dim))) < TOL
        def outcomes(state):
            full = u @ np.kron(prepared,state) @ u.conj().T
            assert abs(np.trace(full[sys_dim:,sys_dim:])) < TOL
            delta = full[:sys_dim,:sys_dim]-state
            return np.array([mean(delta,a),mean(delta,b),mean(delta,w)])
        delta = outcomes(source)
        folded = outcomes(total_read)
        local = outcomes(level_read)
        assert np.allclose(delta,folded,atol=TOL,rtol=0)
        bias = (q-x)*np.sin(angle)**2*(sigma[-1,-1]-sigma[0,0]).real
        expected_b = bias-np.sin(2*angle)*np.imag(np.exp(-1j*chi)*z*c)
        assert abs(delta[1]-expected_b) < TOL and abs(local[1]-bias) < TOL
        energies = delta*[ea,gap_b,step]
        assert abs(energies.sum()) < TOL
        # Transition between distinct initial and final complete energy receipts.
        reduced = expected[:sys_dim,:sys_dim]
        assert np.linalg.norm(reduced[~mask]) < TOL
        raw.append(delta[1])
        rows.append({"phase_quarters":index,"energy_a_b_w":[rounded(v) for v in energies],
                     "hard_initial_battery_number_b_flow":rounded(local[1]),
                     "midpoint_switch_on_probability":rounded(on_chance)})
    contrast = np.hypot(raw[0]-raw[2],raw[1]-raw[3])/2
    assert abs(contrast-abs(z*c*np.sin(2*angle))) < TOL
    return {"round":2733,"battery_levels":d,"full_hamiltonian_dimension":2*sys_dim,
            "port_contrast":rounded(contrast),"battery_neighbour_contrast":rounded(abs(c)),
            "finite_ladder_ceiling":rounded(np.cos(np.pi/(d+1))),"programs":rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    options = ap.parse_args()
    data = (json.dumps(run(),indent=2)+"\n").encode()
    target = HERE/"results.json"
    if options.check:
        assert data == target.read_bytes()
    else:
        with target.open("xb") as dest:
            dest.write(data)
    print("2733 verified",hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
