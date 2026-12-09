"""Exact finite-temperature winding moments for two original charges on the four-site face."""
import argparse
import math
import json
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
L = 4
# 2 cos(2 pi s /12) = C[s] + D[s] sqrt(3)
C = (2,0,1,0,-1,0,-2,0,-1,0,1,0)
D = (0,1,0,0,0,-1,0,-1,0,0,0,1)


def loop_moments(order, U):
    """Trace(-H)^n by integer paths. Total full winding is known modulo 12."""
    total = [[0]*12 for _ in range(order+1)]
    for initial in range(L):
        states = {(0,initial,0):1}
        for step in range(order+1):
            for s in range(12):
                total[step][s] += L*states.get((0,initial,s),0)
            if step == order:
                break
            new = defaultdict(int)
            for (x,y,s), number in states.items():
                if x==y and U:
                    new[x,y,s] += U*number
                for delta in (-1,1):
                    xx,yy = x+delta,y+delta
                    new[xx%L,y,(s-2*(xx//L))%12] += number
                    new[x,yy%L,(s+3*(yy//L))%12] += number
            states = new
    return total


def exact_exp_poly(hist,r,beta):
    a,b = F(0),F(0)
    power = F(1)
    for n,h in enumerate(hist):
        a += power*sum(v*C[(s*r)%12] for s,v in enumerate(h))/2
        b += power*sum(v*D[(s*r)%12] for s,v in enumerate(h))/2
        power *= beta/(n+1)
    return a,b


def signed_order_ten(count_direction):
    # Four + hops of particle one, four signed hops of particle two, two
    # no-hop visits allowed only when the two sites coincide.
    total = 0
    for initial in range(L):
        states = {(0,0,0):1}
        for _ in range(10):
            new = defaultdict(int)
            for (a,b,v),number in states.items():
                if a<4: new[a+1,b,v] += number
                if b<4: new[a,b+1,v] += number
                if v<2 and (a-initial-count_direction*b)%L==0:
                    new[a,b,v+1] += number
            states = new
        total += L*states[4,4,2]
    return total


def full_energies(r,U):
    def one(q):
        shift = np.roll(np.eye(L),1,axis=0).astype(complex)
        shift[0,-1] = np.exp(2j*math.pi*q*r/12)
        return -shift-shift.conjugate().T
    meetings=[float(x==y) for x in range(L) for y in range(L)]
    return np.linalg.eigvalsh(np.kron(one(-2),np.eye(L))+np.kron(np.eye(L),one(3))-U*np.diag(meetings))


def solve():
    U, order = 8,72
    hist = loop_moments(order,U)
    assert np.allclose(full_energies(5,0),full_energies(11,0))
    moment_delta = [sum(h[s]*(D[(5*s)%12]-D[(11*s)%12]) for s in range(12))//2 for h in hist]
    assert moment_delta[:10]==[0]*10 and moment_delta[10] == -1920*U*U
    same,opposite = signed_order_ten(+1),signed_order_ten(-1)
    assert (same,opposite) == (5160,4200)
    # Certified irrational and exponential tail using rational inequalities.
    M = 10**60
    clipped = math.isqrt(3*M*M)
    sqrt_lo,sqrt_hi = F(clipped,M),F(clipped+1,M)
    def enclose(a,b,tail):
        ends = [a+b*sqrt_lo,a+b*sqrt_hi]
        return min(ends)-tail,max(ends)+tail
    rows = {}
    for bt in [F(1,4),F(1,2),F(1)]:
        x = bt*(U+4)
        # ||H|| <= U+4, trace dimension 16, exp(x) < 3^ceil(x).
        tail = 16*3**math.ceil(x)*x**(order+1)/math.factorial(order+1)
        z = {r:exact_exp_poly(hist,r,bt) for r in (5,11)}
        alo,blo=z[11]; ahi,bhi=z[5]
        dl,dh = enclose(alo-ahi,blo-bhi,2*tail)
        zl,zh = enclose(*z[5],tail)
        assert dl>0 and zl>0
        # Convert the certified positive difference to a stable floating-point
        # display. Sign is already certified by the integer/rational recurrence.
        dF = float(math.log1p(float((dl+dh)/(zl+zh)))/bt)
        exact_e = [full_energies(r,U) for r in (5,11)]
        Z = [float(np.exp(-float(bt)*v).sum()) for v in exact_e]
        assert math.isclose(dF,math.log1p((Z[1]-Z[0])/Z[0])/float(bt),rel_tol=3e-5)
        rows[str(bt)] = {"Z11_minus_Z5":float(f"{float((dl+dh)/2):.11g}"),
            "strict_Z_difference_interval_width_below": float(f"{2*float(dh-dl):.3g}"),
            "F5_minus_F11_over_t":float(f"{dF:.10g}"),
            "equal_prior_equilibrium_p11_given_5_or_11":float(f"{Z[1]/(Z[0]+Z[1]):.12g}")}
    return {"U_over_t":U,"thermal_trace_dimension":16,"truncation_order":order,
            "winding_words_one_specific_equal_opposite_orientation":[same,opposite],
            "first_nonzero_n_in_Z11_minus_Z5":10,
            "trace_minus_H_power10_delta_Z11_Z5_in_sqrt3_units":-moment_delta[10],
            "beta_t_cases":rows}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=solve()
    target=HERE/"independent_results.json"
    if args.check:
        assert result==json.loads(target.read_bytes())
        print("3175 independent OK: exact winding multiplicities, order-ten onset and three finite-temperature signs.")
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
