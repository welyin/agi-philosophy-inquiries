"""Real two-station magic-square readout on two pairs of heralded material outputs."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0,1], [1,0]])
Z = np.diag([1,-1])
Y = np.array([[0,-1j],[1j,0]])
H = np.array([[1,1],[1,-1]]) / math.sqrt(2)
SQUARE = [["ZI","IZ","ZZ"],["IX","XI","XX"],["ZX","XZ","YY"]]


def pauli(word):
    ops = dict(I=I, X=X, Y=Y, Z=Z)
    return np.kron(ops[word[0]], ops[word[1]])


def source_block(phase1,phase2,parity=1):
    # Each column is the two-site output after computing, phasing and
    # uncomputing XOR on |++>, written in the physical X basis.
    def raw(phase):
        return np.kron(H,H) @ (np.array([1,phase,phase,1])/2)

    pair = np.outer(raw(phase1),raw(phase2)).reshape(2,2,2,2)
    words = [(0,parity),(1,1^parity)]
    logical = np.array([pair[a,b,c,d] for a,c in words for b,d in words])
    if parity == 0:
        logical = np.kron(Z,I) @ logical
    return logical / np.linalg.norm(logical), float(np.vdot(logical,logical).real)


def classical_best():
    good_rows = [x for x in itertools.product([-1,1],repeat=3) if math.prod(x)==1]
    best = 0
    for rows in itertools.product(good_rows,repeat=3):
        wins = 0
        for col, required in enumerate([1,1,-1]):
            responses = [x for x in itertools.product([-1,1],repeat=3) if math.prod(x)==required]
            wins += max(sum(answer[i]==rows[i][col] for i in range(3)) for answer in responses)
        best = max(wins,best)
    return best


def calculate():
    old = HERE.parent / "../archive_1930_1965/1935"
    inputs = json.loads((old/"inputs.json").read_bytes())
    api = runpy.run_path(str(old/"check.py"))
    theta = math.pi/3
    p_a = inputs["probability_excited_A"]
    gate = api["gate"](api["Z"],2,theta)
    cols = api["LABELS"]
    # A=0, RF5 -> A=1, RF4 when the original Z+ opens the latch.
    transition = abs(gate[cols.index((0,0,1,0)), cols.index((0,1,0,0))])**2
    r = (1-p_a)*transition
    assert math.isclose(r,15/28)
    assert abs(gate[cols.index((1,0,1,0)),cols.index((1,1,0,0))])<1e-13
    blocks = {}
    mixed = {}
    for signs in itertools.product([-1,1],repeat=2):
        phase1,phase2 = [np.exp(2j*s*theta) for s in signs]
        state,h = source_block(phase1,phase2)
        phi = np.array([1,0,0,math.prod(signs)]) / math.sqrt(2)
        assert abs(abs(np.vdot(phi,state))-1)<1e-13 and abs(h-3/8)<1e-13
        blocks[str(signs)] = h
        even,pe=source_block(phase1,phase2,0)
        assert math.isclose(pe,5/8)
        mixed[math.prod(signs)] = h*np.outer(state,state.conj()) + pe*np.outer(even,even.conj())
    score = np.eye(16)/2
    for row in SQUARE:
        mats=[pauli(x) for x in row]
        np.testing.assert_allclose(mats[0]@mats[1]@mats[2],np.eye(4))
        for m in mats:
            assert np.max(np.abs(m.imag)) == 0
            score += np.kron(m,m).real/18
    for col, required in enumerate([1,1,-1]):
        a,b,c=[pauli(row[col]) for row in SQUARE]
        np.testing.assert_allclose(a@b@c,required*np.eye(4))
    ent = np.eye(4).reshape(-1)/2
    eigen = {}
    for letters in itertools.product("IXYZ",repeat=2):
        word="".join(letters)
        bell=np.kron(np.eye(4),pauli(word)) @ ent
        value=float(np.vdot(bell,score@bell).real)
        np.testing.assert_allclose(score@bell,value*bell,atol=1e-12)
        eigen[word]=value
    assert classical_best()==8
    assert sum(math.isclose(v,5/9) for v in eigen.values())==9
    assert sum(math.isclose(v,1/3) for v in eigen.values())==6
    by_rank={}
    for rank in range(1,5):
        state=np.diag([1]*rank+[0]*(4-rank)).reshape(-1)/math.sqrt(rank)
        w=float(state@score@state)
        assert math.isclose(w,(5+rank)/9)
        by_rank[str(rank)]=w
    detect={}
    all_score = {}
    for e1,e2 in itertools.product([1,-1],repeat=2):
        two = np.kron(mixed[e1],mixed[e2]).reshape((2,)*8)
        lr = two.transpose(0,2,1,3,4,6,5,7).reshape(16,16)
        f = float(np.vdot(ent,lr@ent).real)
        w = float(np.trace(lr@score).real)
        assert math.isclose(w,(5+4*f)/9)
        all_score[str((e1,e2))] = w
    ideal_all = all_score[str((1,1))]
    assert math.isclose(ideal_all,43/48)
    for k in [1,4,5,6,8,9,12]:
        bit=1-(1-r)**k
        detect[str(k)]=dict(ideal_full_win=bit**4,maximum_fresh_A_and_wallets_each=8*k,
                            all_quartet_raw_win=bit**4*ideal_all,
                            mean_energy_deposited_in_A_if_stop_per_bit=4*bit)
    practical=detect["9"]["all_quartet_raw_win"]
    assert detect["8"]["all_quartet_raw_win"] < 8/9 < practical
    p=inputs["probability_excited_B"]
    assert p==.25
    prob_positive=(p*p+(1-p)**2)**2
    return dict(herald_given_signs=blocks,quartet_ready_success=9/64,
                classical_best_out_of_9=8,bell_eigenvalues=eigen,
                sharp_maximum_by_Schmidt_number=by_rank,
                all_quartets_by_block_phase_sign=all_score,
                all_quartets_9_read_opportunities_hoeffding_N_both_errors_1pct=
                math.ceil(2*math.log(100)/(practical-8/9)**2),
                independent_unlabelled_signs_score=5/9+4*prob_positive/9,
                threshold_good_sign_pair_probability=.75,thermal_read_once=r,
                finite_thermal_readout=detect,
                forty_perfect_null_p=(8/9)**40,
                null_tail_95_or_more_wins_out_of_100=sum(
                    math.comb(100,j)*(8/9)**j*(1/9)**(100-j) for j in range(95,101)))


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    return round(float(x),10) or 0.


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=rounded(calculate())
    content=(json.dumps(result,indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("Round 1987 independent calculation changed")
    else:
        path.write_bytes(content)
    print("1987 independent",hashlib.sha256(content).hexdigest()[:12])
