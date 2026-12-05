"""A second copy of the physical lineage is the clock. All ports are finite."""
import argparse
import cmath
from fractions import Fraction as F
import hashlib
import json
from math import comb, cos, pi, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
P_HOT = .25
E0 = {0: 1/sqrt(2), 6: 1/sqrt(2)}     # Three bits, last one starts empty.
E1 = {4: 1/sqrt(2), 2: -1/sqrt(2)}
PLUS = {0: .5, 1: -.5, 2: .5, 3: .5}   # Physical two-bit E|+>.
D0 = E1
D1 = {4: 1/sqrt(6), 2: 1/sqrt(6), 1: -2/sqrt(6)}


def born_block(e, n, ref_phase=0.0, common=0.0):
    return {(i, j): x*y*cmath.exp(1j*(n*common+j.bit_count()*ref_phase))
            for i, x in e.items() for j, y in PLUS.items()
            if i.bit_count()+j.bit_count() == n}


def dot(a, b):
    return sum(x.conjugate()*b.get(i, 0) for i, x in a.items())


def heat_kernel():
    # Raising the physical three spins in the one-excitation code.
    upper = []
    for codeword in (D0,D1):
        raised = {}
        for i,x in codeword.items():
            for bit in (4,2,1):
                if not i & bit:
                    raised[i|bit] = raised.get(i|bit,0)+x
        assert abs(sum(codeword.values())) < 1e-14
        upper.append(raised)
    assert abs(dot(*upper)) < 1e-14 and all(abs(dot(u,u)-1)<1e-14 for u in upper)
    return P_HOT


def calibration_swap(theta):
    # Measure both genuine local leaf SWAPs. Product = whole-pair SWAP.
    phased = {j:x*cmath.exp(1j*theta*j.bit_count()) for j,x in PLUS.items()}
    product = {(a,b):x*y for a,x in PLUS.items() for b,y in phased.items()}
    swapped = {(b,a):amp for (a,b),amp in product.items()}
    return dot(product,swapped).real


def process(theta, common=0.0):
    pass_basis = [0.0,0.0]
    bell_and_pass = 0.0
    for n in range(5):
        vectors = [born_block(codeword,n) for codeword in (E0,E1)]
        norms = [dot(vec,vec).real for vec in vectors]
        assert abs(dot(*vectors)) < 1e-14
        allowance = min(norms)
        if allowance <= 0:
            continue
        # Map each normalized launch ray to d_i with its own pass amplitude.
        # Every orthogonal input is rejected by this specific instrument.
        amp = [sqrt(allowance)*dot(vec,born_block(e,n,theta,common))/norm
               for e,vec,norm in zip((E0,E1),vectors,norms)]
        for idx,z in enumerate(amp):
            pass_basis[idx] += abs(z)**2
        bell_and_pass += abs(sum(amp))**2/4
    success = sum(pass_basis)/2
    swap = calibration_swap(theta)
    joint = heat_kernel()*bell_and_pass
    assert abs(joint-(3+3*swap-4*success)/16)<1e-13
    assert abs(success-(5+cos(theta)**2)/8)<1e-13
    return [swap,success,heat_kernel()*success,joint,*pass_basis]


def supply(k):
    N = 2*k
    pop = [F(comb(N,j),4**k) for j in range(N+1)]
    def p(j):
        return pop[j] if 0<=j<=N else F(0)
    total = sum(min(p(n-1),(p(n)+p(n-2))/2) for n in range(N+3))
    loss = max(p(j)-p(j-1) for j in range(N+1))
    assert total==1-loss
    return str(total)


def clean(rows):
    return [round(v,10) for v in rows]


def calculate():
    rows = {}
    for name,distribution in {
        "aligned":[(1,0)],"one_quarter_turn":[(1,pi/2)],
        "binary_same_swap_1_over_4":[(.25,0),(.75,pi)],
        "independent_fair_parity":[(.5,0),(.5,pi)],
        "eight_phase_mixture":[(1/8, j*pi/4) for j in range(8)]
    }.items():
        avg = [sum(w*process(t)[i] for w,t in distribution) for i in range(6)]
        assert max(abs(x-y) for _,t in distribution
                   for x,y in zip(process(t),process(t,.731))) < 1e-13
        rows[name]=clean(avg)
    assert rows["aligned"][:4] == [1,.75,.1875,.1875]
    assert rows["one_quarter_turn"][0]==rows["binary_same_swap_1_over_4"][0]
    return {"columns":["calibration_swap","pass_mixed","heat_and_pass","bell_heat_pass",
                       "pass_e0","pass_e1"],
            "relative_phase_cases":rows,
            "optimal_consumed_if_locked":{str(k):supply(k) for k in (0,1,2,3,4,8,16)},
            "heat_per_pass":P_HOT}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checked=parser.parse_args().check
    result=calculate()
    token=json.dumps(result,indent=2)+"\n"
    path=HERE/"independent_results.json"
    if checked:
        if json.loads(path.read_text(encoding="utf8"))!=result:
            raise SystemExit("stored independent result differs")
        print("2171 independent OK",hashlib.sha256(token.encode()).hexdigest()[:12])
    else:
        path.write_text(token,encoding="utf8")
