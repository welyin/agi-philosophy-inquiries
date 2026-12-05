"""Tune two genuine internal paths and read physical energy parity after joining copies."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE/"independent_results.json"
H = np.array([[1,1],[1,-1]],complex)/math.sqrt(2)
S = np.diag([1,1j])


def same(x,y):
    np.testing.assert_allclose(x,y,atol=2e-11,rtol=0)


def group():
    result = [np.eye(2,dtype=complex)]
    for u in result:
        for gen in (H,S):
            v = gen@u
            if all(abs(np.trace(w.conj().T@v)) < 2-1e-10 for w in result):
                result.append(v)
    assert len(result)==24
    return result


def fock_image(u, occupation, fermion):
    """Apply a single-particle scattering matrix using CCR/CAR in ordered Fock bases."""
    modes = len(occupation)
    vacuum = (0,)*modes
    norm = math.sqrt(math.prod(math.factorial(k) for k in occupation))
    out = {vacuum:1/norm}
    creation = [i for i,k in enumerate(occupation) for _ in range(k)]
    for src in reversed(creation):
        nxt = {}
        for old, amp in out.items():
            for target, element in enumerate(u[:,src]):
                if abs(element)<1e-15 or (fermion and old[target]):
                    continue
                coeff = (-1)**sum(old[:target]) if fermion else math.sqrt(old[target]+1)
                occ = list(old)
                occ[target]+=1
                key = tuple(occ)
                nxt[key] = nxt.get(key,0j)+amp*element*coeff
        out = nxt
    return out


def fock_block(u, basis, fermion=False):
    cols = [fock_image(u,occ,fermion) for occ in basis]
    output = sorted(set().union(*cols))
    a = np.array([[col.get(occ,0j) for col in cols] for occ in output])
    return output,a


def physical_parity(n, fermion):
    inner = [(n-i,i) for i in range(n+1)]
    incoming = [a+b for a in inner for b in inner]
    modes, beam = fock_block(np.kron(H,np.eye(2)),incoming,fermion)
    same(beam.conj().T@beam,np.eye((n+1)**2))
    per_particle = 3 if fermion else 1
    sign = np.array([(-1)**(per_particle*sum(m[2:])) for m in modes])
    observed = beam.conj().T@(sign[:,None]*beam)
    swap = np.eye((n+1)**2).reshape((n+1,)*4).swapaxes(0,1).reshape(observed.shape)
    same(observed,(-1 if fermion else 1)*swap)
    return inner,observed


def tagged_triple(u):
    # Modes are (path=0,1) x (A,B,C0,C1). Determinant pair occupies A and B.
    point = np.kron(u,np.eye(4))
    basis = []
    for path, tag in itertools.product(range(2),repeat=2):
        terms = []
        for a_path in (0,1):
            occ = [0]*8
            occ[4*a_path] = 1
            occ[4*(1-a_path)+1] = 1
            occ[4*path+2+tag] = 1
            terms.append(tuple(occ))
        basis.append(terms)
    block = np.zeros((4,4),complex)
    for j,terms in enumerate(basis):
        cols = [fock_image(point,t,False) for t in terms]
        full = {k:(cols[0].get(k,0)-cols[1].get(k,0))/math.sqrt(2)
                for k in set(cols[0])|set(cols[1])}
        for i,(a,b) in enumerate(basis):
            block[i,j] = (full.get(a,0)-full.get(b,0))/math.sqrt(2)
        same(sum(abs(x)**2 for x in full.values()),1.)
    same(block, np.linalg.det(u)*np.kron(u,np.eye(2)))
    same(block.conj().T@block,np.eye(4))
    return block


def run():
    gates = group()
    results = {}
    row = runpy.run_path(str(HERE.parent/"1848"/"check.py"))["run"]()["rows"]["0.5"]
    original = runpy.run_path(str(HERE.parent/"1840"/"check.py"))
    source = original["physical_inputs"]()
    native = [float(prep[1,1,1].real**3) for prep in source]
    same(sorted(native),[0,8/729])
    rate = np.mean(native)
    same(rate,row["shared"]["selected_per_trial"])
    for n,fermion,title in ((1,True,"Dirac"),(3,False,"KG")):
        inner, read = physical_parity(n,fermion)
        dim = n+1
        averaged = np.zeros_like(read)
        for u in gates:
            path = np.array([[fock_image(u,source,False).get(dest,0j)
                              for source in inner] for dest in inner])
            control = np.kron(np.eye(dim),path)
            averaged += control.conj().T@read@control / len(gates)
        parity = (-1 if fermion else 1)/dim
        same(averaged,np.eye(dim*dim)*parity)
        results[title] = {"dimension":dim,"parity":parity,"odd_given_both":(1-parity)/2}

    # Four physical local triple states realize path fundamental x hidden spectator.
    # Incoming hidden tag singlet, same chosen path inputs for both candidate worlds.
    e = np.eye(2,dtype=complex)
    a = np.array([1,1j])/math.sqrt(2)
    b = np.array([2,1])/math.sqrt(5)
    hidden = (np.kron(np.kron(a,e[0]),np.kron(b,e[1]))
              - np.kron(np.kron(a,e[1]),np.kron(b,e[0])))/math.sqrt(2)
    swap = np.eye(16).reshape(4,4,4,4).swapaxes(0,1).reshape(16,16)
    for u in gates:
        physical = np.kron(np.eye(4),tagged_triple(u))@hidden
        same(np.vdot(physical,swap@physical),-abs(np.vdot(a,u@b))**2)
    # 3/4 spin-singlet plus 1/4 spin-triplet gives <swap_spin>=-1/2.
    same(-.5*(.75*(-1)+.25),.25)
    gap = results["Dirac"]["odd_given_both"] - results["KG"]["odd_given_both"]
    bad = .10
    each_error = .02
    margin = (1-bad)*gap-bad-2*each_error
    return {"group_size":len(gates),"fixed_species":results,
            "correlated_hidden_triple_counterfeits_all_controls":len(gates),
            "two_acceptance_rates":{"independent_signs_between_triplets":round(float(rate**2),14),
                                    "both_triplets_share_sign":round(float(np.mean(np.square(native))),14),
                                    "opposite_signs_between_triplets":round(native[0]*native[1],14)},
            "ideal_original_six_cell_rate_difference_independent_signs":round(float(gap*rate**2),14),
            "conditional_odd_gap":gap,"bad_fraction_limit_no_readout_error":round(gap/(1+gap),12),
            "margin_bad_point1_and_each_read_error_point02":round(margin,10),
            "uniform_control_fair_bits_expected_by_5_bit_rejection":round(20/3,10)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    answer = run()
    if args.check:
        if answer != json.loads(OUT.read_bytes()):
            raise ValueError("1849 independent results differ")
        print("1849 independent PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
    else:
        OUT.write_text(json.dumps(answer,indent=2)+"\n",encoding="utf8")
