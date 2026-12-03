"""Joint transfer, signed finite heat and subsequent mechanical readings."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np

here = Path(__file__).resolve().parent
prior = runpy.run_path(str(here.parent / "2439/check.py"))
thermal = runpy.run_path(str(here.parent / "2440/independent_check.py"))
identity = np.eye(2)
had = prior["H"]


def extract_original():
    exchange, rotate = prior["swap"], prior["rotate"]
    controlled, pair = prior["controlled"], prior["pair_unitary"]
    p, r = exchange(0, 1), exchange(1, 2)
    etotal = sum((np.eye(16)-exchange(i,j))/2 for i,j in itertools.combinations(range(4), 2))
    energy, basis = np.linalg.eigh(etotal)
    singlets = basis[:, np.isclose(energy, 3)]
    chirality = 1j*(p@r-r@p)/np.sqrt(3)
    _, yvec = np.linalg.eigh(singlets.conj().T @ chirality @ singlets)
    zero = singlets @ yvec[:, -1]
    source = np.column_stack([zero, p@zero])
    angles = json.loads((here.parent / "2438/results.json").read_bytes())["calibrated_bond_pulse_angles"]
    dress = rotate(r, angles[1]) @ rotate(p, angles[0])
    rev_control = (np.kron(had, np.eye(16)) @ np.kron(np.diag([1,-1j]), np.eye(16))
                   @ controlled(dress@r@dress.conj().T) @ controlled(p) @ np.kron(had, np.eye(16)))
    swap_source = controlled(p) @ rev_control @ controlled(p)
    low, high = ["10","01"], ["01","10"]
    prepare = (np.kron(pair(low, prior["X"]@had), pair(high, prior["X"]@had))
               @ dress @ rotate(r,np.pi/4) @ dress.conj().T)
    def swap_address(flip, address_h):
        rail_h = np.kron(had, np.eye(16))
        ctrl = controlled(flip)
        address_z = address_h @ flip @ address_h.conj().T
        return ctrl @ rail_h @ controlled(address_z) @ rail_h @ ctrl
    swap_low = swap_address(p, np.kron(pair(low,had),np.eye(4)))
    swap_high = swap_address(exchange(2,3), np.kron(np.eye(4),pair(high,had)))
    def rail_on(data, op, axis):
        # The axis at index 1 of the view is the rail that actually touches the four leaves.
        order = (1-axis, axis, 2, 3)
        x = np.transpose(data, order).reshape(2,32,4)
        x = np.einsum("ij,rjc->ric",op,x).reshape(2,2,16,4)
        return x.transpose(np.argsort(order))
    inputs = np.zeros((2,2,16,4),complex)
    expected = np.zeros_like(inputs)
    for i,j in itertools.product(range(2),repeat=2):
        inputs[0,0,int(low[i]+high[j],2),2*i+j] = 1
        expected[0,j,:,2*i+j] = source[:,i]
    v = rail_on(rail_on(inputs, swap_high, 1), swap_low, 0)
    v = np.einsum("ba,ijac->ijbc",prepare.conj().T,v)
    v = rail_on(v,swap_source,0)
    phase = np.vdot(expected,v)/4
    assert abs(abs(phase)-1) < 1e-9 and np.allclose(v,phase*expected,atol=1e-9)
    return 4


def clean(v):
    return round(float(np.real(v)),10) + 0.


def compute():
    config = json.loads((here / "inputs.json").read_bytes())
    columns = extract_original()
    heat_ref = json.loads((here / config["parent_thermal"]).read_bytes())["rows"][0]
    heat_qubit, flip = thermal["history"], thermal["p_bond"]
    diagonal, eigenvectors = np.linalg.eigh(heat_qubit)
    zero = eigenvectors[:, diagonal.argmax()]
    logical = np.column_stack([zero,flip@zero])
    reference_q = heat_ref["signed_port1_each"][0]
    retention = heat_ref["chirality_retention"]
    propagator = thermal["thermodynamic_contact"](config["pulse_time"])
    counts = thermal["counts"]
    prob = config["thermal_excitation_probability"]
    weights = np.prod(np.where(counts,prob,1-prob),axis=1)
    def observe(rho, setting):
        turn = identity if setting == "Z" else had
        physical = logical @ turn @ rho @ turn.conj().T @ logical.conj().T
        z = np.trace(heat_qubit@physical).real
        joint = propagator @ np.kron(np.diag(weights),physical) @ propagator.conj().T
        blocks = joint.reshape(8,2,8,2)
        after = np.trace(blocks,axis1=0,axis2=2)
        gains = np.diag(np.trace(blocks,axis1=1,axis2=3)).real @ counts - prob
        rulers=[]
        for sign in (1,-1):
            gate=(identity-sign*1j*flip)/np.sqrt(2)
            rulers.append((4-2*np.trace(thermal["r_bond"]@gate@after@gate.conj().T)).real)
        score=(rulers[1]-rulers[0])/(2*np.sqrt(3))
        assert abs(reference_q*z-gains[1])<1e-9 and abs(retention*z-score)<1e-9
        return dict(axis=setting, port1=clean(gains[1]), plus_ruler=clean(rulers[0]),
                    minus_ruler=clean(rulers[1]), ruler_difference_normalized=clean(score))
    # In the Heisenberg picture the two pointers must agree on every input, including
    # the imaginary coherence that is absent from the phase-matched holdouts below.
    for pauli in (np.diag([1.,-1.]), prior["X"], np.array([[0,-1j],[1j,0]])):
        for sign in (-1,1):
            for axis in ("Z","X"):
                observe((identity+sign*pauli)/2,axis)
    preparations=[("specified",.75,0.),("tree_plus",(2-np.sqrt(3))/4,-2*np.pi/3),
                  ("tree_minus",(2+np.sqrt(3))/4,-2*np.pi/3)]
    rows=[]
    for name,weight,phase in preparations:
        seed=np.array([np.sqrt(weight),0.,0.,np.exp(1j*phase)*np.sqrt(1-weight)])
        shared=np.outer(seed,seed.conj())
        for leaked in (False,True):
            resource=np.diag(np.diag(shared)) if leaked else shared
            for basis in ("Z","phase_matched_X"):
                vectors=identity if basis=="Z" else np.diag([1,np.exp(1j*phase)])@had
                avg=np.zeros((2,2),complex)
                for t in range(2):
                    index=np.kron(identity,vectors[:,t,None])
                    sub=index.conj().T@resource@index
                    chance=np.trace(sub).real
                    avg += sub
                    rows.append(dict(preparation=name,which_address_leaked=leaked,high_basis=basis,
                                     high_label=t,probability=clean(chance),
                                     local_measurements=[observe(sub/chance,a) for a in ("Z","X")]))
                assert np.allclose(avg,np.diag([weight,1-weight]))
    s=rows[2]["local_measurements"][1]
    assert np.isclose(s["port1"],.0114721106)
    assert abs(rows[6]["local_measurements"][1]["port1"])<1.e-9
    return dict(round=2441, joint_address_columns_returned=columns,
                signal_scale_gap=reference_q, retained_chirality=retention, conditions=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(compute(),indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    out=here/"results.json"
    if args.check or out.exists():
        assert out.read_bytes()==data
    else:
        with out.open("xb") as stream:
            stream.write(data)
    print("2441 primary",hashlib.sha256(data).hexdigest()[:12])

