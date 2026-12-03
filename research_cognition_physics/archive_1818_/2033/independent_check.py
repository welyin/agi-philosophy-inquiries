"""A finite energy source, a passive optical port, and a late material phase ticket."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from math import comb, sqrt
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
N = np.arange(3)
FREQ = 2*np.pi/3


def close(first, second):
    np.testing.assert_allclose(first, second, atol=3e-12, rtol=0)


def exact(value):
    value = float(np.real_if_close(value))
    rational = F(value).limit_denominator(100000)
    close(float(rational), value)
    return str(rational)


def material():
    old = runpy.run_path(str(HERE.parent/"2009/independent_check.py"))
    for sign in (0, 1):
        state = old["prepared_leaf_pairs"](sign)[0]
        accepted = old["block"](state, 1)
        close(accepted, accepted[0,0]*np.eye(3))
        close(abs(accepted[0,0])**2, 1/8)


def emitted():
    # A three-level emitter and two number-selective packet contacts.
    # The third level of each outgoing packet is later needed by the splitter.
    state = np.zeros((3,3,3),complex)
    state[2,0,0] = 1
    half = np.eye(9,dtype=complex)
    for n in (1,2):
        block = [n*3, (n-1)*3+1]
        half[np.ix_(block,block)] = np.array([[1,-1j],[-1j,1]])/sqrt(2)
    close(half.conj().T@half,np.eye(9))
    energy = np.diag((N[:,None]+N).ravel())
    close(half@energy,energy@half)
    for packet in (1,2):
        order = [0,packet,3-packet]
        rotated = half@state.transpose(order).reshape(9,3)
        state = rotated.reshape(3,3,3).transpose(np.argsort(order))
    amps = state.reshape(3,9)
    close(np.diag(amps@amps.conj().T),[1/4,1/2,1/4])
    for bank,left,right in product(N,repeat=3):
        if bank+left+right != 2:
            close(state[bank,left,right],0)
    return amps.T@amps.conj()


def shift(field, left, right):
    phase = np.exp(1j*(left*N[:,None]+right*N)).ravel()
    return phase[:,None]*field*phase.conj()


def corr(field):
    a = np.diag(np.sqrt([1.,2.]),1)
    ops = [np.kron(a,np.eye(3)),np.kron(np.eye(3),a)]
    return np.array([[np.trace(field@p.conj().T@q) for q in ops] for p in ops])


def splitter():
    # Unitary on the occupied total-number sectors (and identity above two).
    gate = np.eye(9)
    ids = [3,1]
    gate[np.ix_(ids,ids)] = np.array([[1,1],[1,-1]])/sqrt(2)
    ids = [6,4,2]  # |20>, |11>, |02>
    gate[np.ix_(ids,ids)] = np.array([[1,sqrt(2),1],
                                      [sqrt(2),0,-sqrt(2)],
                                      [1,-sqrt(2),1]])/2
    close(gate.T@gate,np.eye(9))
    return gate


def loaded(field, eta=1):
    gate = splitter()
    output = (gate@field@gate.T).reshape(3,3,3,3)
    load = np.trace(output,axis1=1,axis2=3)
    close(load,np.diag(np.diag(load)))
    probability = np.diag(load).real
    loss = np.array([[comb(n,k)*eta**k*(1-eta)**(n-k) if k<=n else 0
                      for n in N] for k in N])
    return loss@probability


def battery(p, j):
    # A conservation-law extension of a transposition of two load levels;
    # a finite work register begins in level 1, independent of the load.
    low,high = (1,2) if j==0 else (0,1)
    gate = np.eye(9)
    for n in (1,2):
        m,k = low*3+n, high*3+n-1
        gate[[m,k]] = gate[[k,m]]
    energy=np.diag((N[:,None]+N).ravel())
    close(energy@gate,gate@energy)
    close(gate.T@gate,np.eye(9))
    final = np.square(gate)@np.kron(p,[0,1,0])
    credit = N@final.reshape(3,3).sum(axis=0)-1
    close(credit, p[high]-p[low])
    return credit


def run():
    material()
    source=emitted()
    common=sum(shift(source,FREQ*j,FREQ*j) for j in range(3))/3
    separate=sum(shift(source,FREQ*j,FREQ*k) for j,k in product(range(3),repeat=2))/9
    close(corr(common),[[1/2,1/4],[1/4,1/2]])
    close(corr(separate),np.eye(2)/2)
    for field in (common,separate):
        for i,j in ((0,2),(1,3)):
            close(np.trace(field.reshape(3,3,3,3),axis1=i,axis2=j),np.diag([.5,.5,0]))
    cases=[shift(source,0,np.pi if j==0 else 0) for j in range(3)]
    shared=sum(cases)/3
    close(corr(shared),[[1/2,1/12],[1/12,1/2]])
    loss_results={}
    for eta in (1., .8):
        p=loaded(shared,eta)
        true=sum(battery(loaded(cases[j],eta),j) for j in range(3))/3
        stale=sum(battery(p,j) for j in range(3))/3
        close(true-stale,eta/3)
        close(true,-2/3+11*eta/12-eta**2/8)
        close(stale,-2/3+7*eta/12-eta**2/8)
        loss_results[exact(eta)]={"unconditional_port_distribution":list(map(exact,p)),
            "port_mean":exact(p@N),"true_credit":exact(true),"stale_credit":exact(stale),
            "credit_difference":exact(true-stale)}
    return {"common_source_and_dephased_max_passive_one_port_means":[
                exact(np.linalg.eigvalsh(corr(s))[-1]) for s in (common,separate)],
            "finite_donor_residual_probabilities":["1/4","1/2","1/4"],
            "phase_locked_and_dephased_load_levels":[list(map(exact,loaded(s))) for s in (common,separate)],
            "held_out_fringe_visibility":exact(2*abs(corr(shared)[0,1])/np.trace(corr(shared)).real),
            "conditioned_ideal_load_for_trit_0_or_1_2":[list(map(exact,loaded(s))) for s in cases[:2]],
            "truth_or_stale_when_the_page_opens_after_deposit":loss_results,
            "two_material_tickets_one_pass":"9/64",
            "ideal_credit_difference_per_two_ready_roots_given_all_other_supplies":"3/64"}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    out=HERE/"independent_results.json"
    if args.check:
        if data!=out.read_bytes():
            raise SystemExit("2033 independent result changed")
    else:
        out.write_bytes(data)
    print("2033 independent",hashlib.sha256(data).hexdigest()[:12])
