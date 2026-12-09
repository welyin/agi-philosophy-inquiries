"""A fixed-magnetization interference and decoding circuit on the original arrows."""

import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "independent_results.json"
OLD = runpy.run_path(str(HERE.parent / "3199" / "check.py"))


def evolve(diag, edge, coupling, duration):
    h = np.diag(np.array(diag, dtype=float))
    if edge is not None:
        l,r = edge
        h[l,r] = h[r,l] = coupling
    w,v = np.linalg.eigh(h)
    return (v * np.exp(-1j * duration * w)) @ v.conj().T


def swap_control(diag, edge):
    l,r = edge
    delta = abs(diag[l]-diag[r])/2
    if delta == 0:
        duration = math.pi/2
        unitary = evolve(diag,edge,1.,duration)
    else:
        on = math.pi/(2*math.sqrt(2)*delta)
        off = math.pi/(2*delta)
        outer = evolve(diag,edge,delta,on)
        unitary = outer @ evolve(diag,None,0.,off) @ outer
        duration = 2*on+off
    assert np.isclose(abs(unitary[l,r]),1.)
    return unitary, duration


def analyze():
    inp = OLD["INPUT"]
    count_a, coords, edges, _ = OLD["graph"](inp["conventional_box"])
    length = len(coords)
    bits = list(map(int,inp["expected_final_bits_in_edge_order"]))
    qfun = lambda bitstring: OLD["charges"](bitstring,edges,length)
    efun = lambda bitstring: OLD["energy"](qfun(bitstring))
    path = [0,15,14,20]
    one, two = inp["adjacent_positive_dimers"]
    assert [edges[path[0]],edges[path[-1]]] == [tuple(one),tuple(two)]
    for i,j in zip(path,path[1:]):
        assert len(set(edges[i]) & set(edges[j])) == 1
    assert [bits[k] for k in path] == [1,0,0,1]
    original = sum(bits)
    # Reversibly distribute the A=3 negative source over A=3 and B=42.
    setup_costs = [efun(bits)]
    for i,j in [(0,15),(15,12)]:
        assert bits[i] == 1 and bits[j] == 0 and len(set(edges[i]) & set(edges[j])) == 1
        bits[i],bits[j] = bits[j],bits[i]
        setup_costs.append(efun(bits))
    q = qfun(bits)
    assert q[3]==q[42]==-1
    ranges = [one,two,[3,42],[6],[34]]
    base = bits.copy()
    for k in path:
        base[k] = 0
    diags,group_charges = [],[]
    for k in path:
        b = base.copy()
        b[k] = 1
        assert sum(b)==original and sum(qfun(b)[:count_a])==0
        diags.append(efun(b))
        group_charges.append([sum(qfun(b)[v] for v in side) for side in ranges])
    # Restriction to these four states is exact while other exchanges are disabled.
    u01,t01 = swap_control(diags,(0,1))
    u12,t12 = swap_control(diags,(1,2))
    routing = u12 @ u01
    assert np.isclose(abs(routing[2,0]),1) and np.isclose(abs(routing[3,3]),1)
    balanced_time = math.pi/(2*math.sqrt(2))
    half = evolve(diags,(2,3),1.,balanced_time)
    # Wait with the measured Ising splitting to equalize the two detector phases.
    first = half[2,2]*routing[2,0]
    last = half[2,3]*routing[3,3]
    assert np.isclose(abs(first),abs(last))
    phase_speed = diags[3]-diags[2]
    delay = (-np.angle(first/last)) % (2*math.pi) / phase_speed
    read = half @ evolve(diags,None,0.,delay) @ routing
    def detector(amp):
        return float(abs((read @ amp)[2])**2)
    plus = np.array([1.,0.,0.,1.])/math.sqrt(2)
    minus = np.array([1.,0.,0.,-1.])/math.sqrt(2)
    incoherent = (abs(read[2,0])**2 + abs(read[2,3])**2)/2
    assert np.allclose([detector(plus),detector(minus),incoherent],[1.,0.,.5])
    # Identity transfer to the local pair, up to known phases; tests a remote Bell partner.
    encoded = routing[np.ix_([2,3],[0,3])]
    corrected = np.diag(np.exp(-1j*np.angle(np.diag(encoded)))) @ encoded
    assert np.allclose(corrected,np.eye(2))
    setup_time = sum(swap_control(c,(0,1))[1] for c in zip(setup_costs,setup_costs[1:]))
    return {"initial_and_compensated_spin_number":original, "negative_reference_bond":12,
            "active_link_ids":path, "setup_state_energies_in_Jzz":setup_costs,
            "setup_time_hbar_over_Jzz":setup_time,
            "four_mode_energies_in_Jzz":diags, "regional_charge_of_each_mode":group_charges,
            "decode_time_hbar_over_Jzz":t01+t12, "phase_wait_hbar_over_Jzz":delay,
            "full_read_window_hbar_over_Jzz":t01+t12+delay+balanced_time,
            "plus_minus_incoherent_detector": [detector(plus),detector(minus),float(incoherent)],
            "corrected_partner_entanglement_fidelity":float(abs(np.trace(corrected)/2)**2)}


def quantize(x):
    if isinstance(x,dict):
        return {k:quantize(v) for k,v in x.items()}
    if isinstance(x,list):
        return [quantize(v) for v in x]
    if isinstance(x,float):
        return 0. if abs(x)<1e-12 else float(f"{x:.10g}")
    return x


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=quantize(analyze())
    if parser.parse_args().check:
        assert result==json.loads(OUT.read_text(encoding="utf-8"))
        print("3200 independent check passed")
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
