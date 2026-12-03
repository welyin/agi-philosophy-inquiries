"""The charge of a repeated same-seed transaction and a paid single-quantum transfer."""
import argparse
from collections import deque
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
AP,AD,BP,BD = range(4)


def load_source(cfg):
    path = HERE/cfg["file_source"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["source_sha256"]:
        raise ValueError("The historical source has changed")
    spec = importlib.util.spec_from_file_location("thermal_root",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def charge(state):
    t,j,w,r,h = state
    return (6*j+3*r+2*h+6*int(t!=AP))%12


def support(states, src, old):
    # Work is reconstructed from the conserved energy; states imposes all cutoffs.
    t,j,w,r,h = src
    m = old.H.TREE.LEVEL
    levels = [m[k] for k in ("A_parent","A_daughter","B_parent","B_daughter")]
    total = levels[t]+j*j+w+r+h
    candidates = []
    for a,b,delta_j,delta_r in ((AP,AD,0,old.H.TREE.EMIT[0]),
                                (AD,BD,old.H.TREE.KICKS[0],0),
                                (AP,BP,old.H.TREE.KICKS[1],0),
                                (BP,BD,0,old.H.TREE.EMIT[1])):
        if t in (a,b):
            direction = 1 if t==a else -1
            candidates.append((b if t==a else a,j+direction*delta_j,r+direction*delta_r,h))
    # H.contact lists nonzero forward columns; allow their actual Hermitian adjoints too.
    if h < old.H.ACTIVE:
        low = h%(2*old.H.GAP)<old.H.GAP
        for j_low,j_high in ((2,1),(-2,-1)):
            if low and j==j_low:
                candidates.append((t,j_high,r,h+old.H.GAP))
            if not low and j==j_high:
                candidates.append((t,j_low,r,h-old.H.GAP))
    for tt,jj,rr,hh in candidates:
        dst = (tt,jj,total-levels[tt]-jj*jj-rr-hh,rr,hh)
        if dst in states:
            assert charge(src)==charge(dst)
            yield dst


def finite_component(start, old, bound):
    matter = old.H.TREE.LEVEL
    levels = [matter[k] for k in ("A_parent","A_daughter","B_parent","B_daughter")]
    t,j,w,r,h = start
    total = levels[t]+j*j+w+r+h
    states = set()
    for tt,jj,rr,hh in itertools.product(range(4),range(-bound,bound+1),
                                           range(min(total,old.H.TOP)+1),
                                           range(min(total,old.H.TOP)+1)):
        ww = total-levels[tt]-jj*jj-rr-hh
        if 0 <= ww <= old.H.THERM["work_top"]:
            states.add((tt,jj,ww,rr,hh))
    seen, queue = {start}, deque([start])
    while queue:
        src = queue.popleft()
        for dst in support(states,src,old):
            if dst not in seen:
                queue.append(dst)
                seen.add(dst)
    same = {s for s in states if s[0]==BD and charge(s)==charge(start)}
    blocked = sorted(same-seen)
    assert blocked and all(charge(s)==charge(start) for s in seen)
    return dict(rotor_cap=bound, energy=total, states_in_energy_shell=len(states),
                reached_all_tags=len(seen), reached_B=sum(s[0]==BD for s in seen),
                B_at_same_charge=len(same), same_charge_unreachable_example=list(blocked[0]))


def mode_contact(number):
    p = 1/number
    angle = math.asin(math.sqrt(p))
    coupling = np.zeros((number+1, number+1))
    for k in range(number):
        coupling[k,k+1]=coupling[k+1,k]=math.sqrt((number-k)*(k+1))
    energies, vectors = np.linalg.eigh(coupling)
    column = vectors @ (np.exp(-1j*angle*energies)*vectors[0,:])
    law = [math.comb(number,k)*p**k*(1-p)**(number-k) for k in range(number+1)]
    np.testing.assert_allclose(abs(column)**2, law, atol=1e-13,rtol=0)
    assert abs(sum(k*pk for k,pk in enumerate(law))-1)<1e-13
    return dict(p_one_quantum=round(law[1],10), odd_final_radiation=round(sum(law[1::2]),10),
                changed_mod_twelve=round(sum(v for k,v in enumerate(law) if k%12),10),
                mean_new_heat=1, coherent_model=True)


def old_work_radiation_comparator():
    # The optional 2221 mixer acts on W,R. It does not touch h.
    n = 16
    generator = np.zeros((n+1,n+1))
    for r in range(n):
        generator[r,r+1]=generator[r+1,r]=math.sqrt((r+1)*(n-r))
    energies, vectors = np.linalg.eigh(generator)
    column = vectors @ (np.exp(-1j*math.pi*energies/4)*vectors[14,:])
    assert abs(sum(abs(column[1::2])**2)-0.5)<1e-13
    return dict(initial_W_R_H=[2,14,0], odd_radiation_probability=0.5,
                final_W2_R13_H1_returned_heat_battery_probability=0.0)


def verify_shared_socket(number):
    """A physically interchangeable input socket for R or H, with W as the bus."""
    theta = math.asin(1/math.sqrt(number))
    def balanced(a,b):
        block = np.eye(3,dtype=complex)
        block[a,a]=block[b,b]=1/math.sqrt(2)
        block[a,b]=block[b,a]=-1j/math.sqrt(2)
        return block
    wr,wh = balanced(0,1),balanced(0,2)
    exchange = wh@wh
    middle = wr.conj().T @ np.diag([1,np.exp(2j*theta),1]) @ wr
    via = exchange.conj().T @ middle @ exchange
    np.testing.assert_allclose(via[0], [1,0,0],atol=1e-13)
    np.testing.assert_allclose(via[:,0], [1,0,0],atol=1e-13)
    target = np.array([[math.cos(theta),-1j*math.sin(theta)],
                       [-1j*math.sin(theta),math.cos(theta)]])
    transform = via[1:,1:]
    left = np.diag([target[0,0]/transform[0,0],target[1,0]/transform[1,0]])
    right = np.diag([1,target[0,1]/(left[0,0]*transform[0,1])])
    np.testing.assert_allclose(abs(np.diag(left)), [1,1],atol=1e-13)
    np.testing.assert_allclose(abs(np.diag(right)), [1,1],atol=1e-13)
    np.testing.assert_allclose(left @ transform @ right, target,atol=1e-13)


def calculate(cfg):
    old = load_source(cfg)
    m = old.H.TREE.LEVEL
    kicks = old.H.TREE.KICKS
    emits = old.H.TREE.EMIT
    route = (kicks[0]-kicks[1],emits[0]-emits[1],0)
    heat = [(jh-jl,0,old.H.GAP) for jl,jh in ((2,1),(-2,-1))]
    matrix = np.array([route,*heat])
    determinant = round(np.linalg.det(matrix))
    assert abs(determinant)==12 and np.all((matrix @ [6,3,2])%12==0)
    # The map from Z^3 onto Z/12 is surjective and its kernel has the same index.
    assert math.gcd(12,6,3,2)==1
    # An archived heat sorting can send h=1 to h=2 with a one-rung battery payment.
    perm = [0,2,4,1,3,5]
    assert math.gcd(12,*(2*(dest-src) for src,dest in enumerate(perm)))==2
    orientation, columns = old.histories(cfg["initial_heat"],cfg["stock"])
    assert orientation==1 and np.isclose(abs(columns[0,0]),0.5)
    j0,work,r0 = cfg["stock"]
    start = (BD,1,work-9,r0+14,cfg["initial_heat"])
    assert start==(BD,1,2,14,0) and m["B_daughter"]==7
    one = mode_contact(start[3])
    verify_shared_socket(start[3])
    stock_law = old.H.gibbs(old.H.THERM["work_top"],old.H.RATIO)
    receiver_law = old.H.gibbs(old.H.TOP,old.H.RATIO)
    ready = float(stock_law[work]*receiver_law[r0]*receiver_law[0])*(1/3)*(1/2)*(5/8)
    return dict(round=2310, generators_in_j_r_h=matrix.tolist(), lattice_index=abs(determinant),
                initial_measured_state=list(start), starting_charge=charge(start),
                every_old_radiation_jump_even=all(e%2==0 for e in emits),
                finite_graphs=[finite_component(start,old,b) for b in cfg["rotor_bounds_compared"]],
                extra_exchange=one, original_final_N_given_active_shell=5/8,
                optional_old_two_mode_comparator=old_work_radiation_comparator(),
                ready_fraction_of_original_supply=round(ready,12),
                odd_result_fraction_of_original_supply=round(ready*one["odd_final_radiation"],12),
                conditional_on_new_port_and_old_corrections=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    payload=(json.dumps(calculate(json.loads((HERE/"inputs.json").read_bytes())),
                        indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if path.read_bytes()!=payload:
            raise SystemExit("2310 result mismatch")
    else:
        with path.open("xb") as f:
            f.write(payload)
    print("2310", hashlib.sha256(payload).hexdigest()[:12])
