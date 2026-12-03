"""Three local, real Jaynes--Cummings controls. Integer interval pulse certificate."""
import argparse
import hashlib
import json
from fractions import Fraction
from math import cos, factorial, isqrt, pi, sin, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = 10**30
ZERO = (0, 0)
ONE = (D, D)
BITS = [4, 2, 1]


def point(x):
    r = Fraction(x) * D
    return r.numerator // r.denominator, -(-r.numerator // r.denominator)


def add(x, y):
    return x[0]+y[0], x[1]+y[1]


def minus(x):
    return -x[1], -x[0]


def times(x, y):
    p = [a*b for a in x for b in y]
    return min(p)//D, -(-max(p)//D)


def invsqrt(n):
    lo = isqrt(D*D//n)
    return lo, lo+1


def mul(x, y):
    return [[sum(a*b for a, b in zip(row, col)) for col in zip(*y)] for row in x]


def tr(x):
    return list(map(list, zip(*x)))


def eye(interval=False):
    if interval:
        return [[ONE if i == j else ZERO for j in range(7)] for i in range(7)]
    return [[int(i == j) for j in range(7)] for i in range(7)]


def comm(x, y):
    return [[a-b for a,b in zip(row,col)] for row,col in zip(mul(x,y),mul(y,x))]


def generators():
    # D_0=sqrt(2), others 1, real similarity: D^{-1} A D becomes integral.
    gs=[]
    for bit in BITS:
        a = [[0]*7 for _ in range(7)]
        for s in range(7):
            if not s & bit and s.bit_count()<2:
                a[s|bit][s] = 2-s.bit_count()
                a[s][s|bit] = -1
        gs.append(a)
    isolated = 0
    for i, first in enumerate(gs):
        for j, second in enumerate(gs):
            if i == j:
                continue
            nested = comm(comm(first,second),first)
            diff = [[(b-v)//2 for b,v in zip(r,t)] for r,t in zip(second,nested)]
            assert all(nested[m][n] == (-1 if m & BITS[i] else 1)*second[m][n]
                       for m in range(7) for n in range(7))
            assert sum(v != 0 for row in diff for v in row) == 2
            isolated += 1
    return isolated


def trig(angle, weight_squared):
    # Exact rational polynomial, with a rigorously bounded final Taylor tail.
    a = Fraction(angle)
    x2 = weight_squared*a*a
    assert x2 <= 25
    c, s = Fraction(1), Fraction(1)
    cterm, sterm = c, s
    for k in range(1, 35):
        cterm *= -x2 / ((2*k-1)*(2*k))
        sterm *= -x2 / ((2*k)*(2*k+1))
        c += cterm
        s += sterm
    assert Fraction(5**70, factorial(70)) < Fraction(1,D)
    def enclose(x):
        lo, hi=point(x)
        return lo-1, hi+1
    wi = ONE if weight_squared == 1 else times(point(2), invsqrt(2))
    return enclose(c), times(times(wi, point(a)), enclose(s))


def pulse_word(angles, sites=BITS):
    mat = eye(True)
    for index, angle in enumerate(angles):
        bit = sites[index % len(sites)]
        for s in range(7):
            if s & bit or s.bit_count() == 2:
                continue
            c, v = trig(angle, 2 - s.bit_count())
            lower, upper = mat[s], mat[s|bit]
            mat[s] = [add(times(c,x),minus(times(v,y))) for x,y in zip(lower,upper)]
            mat[s|bit] = [add(times(v,x),times(c,y)) for x,y in zip(lower,upper)]
    return mat


def register_basis():
    q = invsqrt(2)
    v = invsqrt(6)
    e0, e1, d = [[ZERO]*7 for _ in range(3)]
    e0[0] = e0[6] = q
    e1[4],e1[2] = q,minus(q)
    d[4],d[2],d[1] = v,v,times(point(-2),v)
    return [e0,e1,d]


def target_maps():
    e0,e1,d=register_basis()
    cycle=eye(True)
    for old,new in ((e0,e1),(e1,d),(d,e0)):
        for i in range(7):
            for j in range(7):
                cycle[i][j]=add(cycle[i][j],times(add(new[i],minus(old[i])),old[j]))
    # Exact lifted H_y/CNOT circuit on the four states with C=0.
    birth=eye(True)
    q=invsqrt(2)
    for col,m1 in enumerate([0,3,2,1]):
        for row in range(4):
            birth[2*row][2*col] = ZERO
        for action in (0,1):
            m2=2*action+(m1%2)
            row=[0,1,3,2][m2]
            birth[2*row][2*col]=minus(q) if m1//2==1 and action==0 else q
    return birth,cycle


def frobenius_units(x,y):
    sum2=0
    for r,s in zip(x,y):
        for a,b in zip(r,s):
            err=add(a,minus(b))
            sum2+=max(abs(err[0]),abs(err[1]))**2
    return isqrt(sum2)+1


def midpoint(mat):
    return [[(a+b)/(2*D) for a,b in row] for row in mat]


def matmul_interval(x,y):
    out=[]
    for row in x:
        entries=[]
        for column in zip(*y):
            products=[times(a,b) for a,b in zip(row,column)]
            entries.append((sum(a for a,_ in products),sum(b for _,b in products)))
        out.append(entries)
    return out


def certified_joint(birth,cycle,early,logged,phot):
    right=matmul_interval(cycle,tr(early))
    left=matmul_interval(early,[[r[0],r[2]] for r in birth])
    total=ZERO
    for level in ([0,1,2] if logged else [None]):
        projected=[r if level in (None,2-m.bit_count()) else [ZERO,ZERO]
                   for m,r in enumerate(left)]
        k=matmul_interval(register_basis()[1:],matmul_interval(right,projected))
        trace=add(k[0][0],k[1][1])
        total=add(total,times(trace,trace))
    lo,hi=times(total,point(phot/4))
    grid=10**20
    return [lo//grid,-(-hi//grid)]


def holdout(birth,cycle,early,measure,phot):
    # Distinct original Choi labels are columns. All receipts, including escapes,
    # are counted. Use the forward halfword transpose only as a matrix identity.
    later=mul(cycle,tr(early))
    initial=mul(early,[[r[0],r[2]] for r in birth])
    low=midpoint(register_basis()[1:])
    total_bell=0.
    code=0.
    offcode_absorb=0.
    for selected in ([0,1,2] if measure else [None]):
        branch=mul(later,[row if selected in (None,2-m.bit_count()) else [0.,0.]
                          for m,row in enumerate(initial)])
        kraus=mul(low,branch)
        code+=sum(v*v for row in kraus for v in row)/2
        total_bell+=(kraus[0][0]+kraus[1][1])**2/4
        # Symmetric N=0,2 raise with sqrt(3); N=1 symmetric raises with 2.
        for ref in (0,1):
            offcode_absorb+=(branch[0][ref]**2+
                             sum(branch[m][ref] for m in (3,5,6))**2/3)/2
    return {"in_lower_protected_code":code,"lower_code_and_Bell":total_bell,
            "positive_heat_and_encoded_Bell":phot*total_bell,
            "positive_heat_all_matter":phot*(code+offcode_absorb*sin(pi*sqrt(3)/2)**2)}


def rounded(d):
    if isinstance(d,dict):
        return {k:rounded(v) for k,v in d.items()}
    return round(d,10) if isinstance(d,float) else d


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    assert cfg["total_excitations"] == 2 and cfg["target_interval_precision_digits"] == 30
    assert cfg["shell_basis"]==[format(i,"03b") for i in range(7)]
    assert cfg["sites_per_visit_cycle"]==["A","B","C"]
    assert cfg["birth_sites_per_visit_cycle"]==["A","B"]
    birth=pulse_word(cfg["birth_angles"],BITS[:2])
    cycle=pulse_word(cfg["encoder_angles"])
    early=pulse_word(cfg["encoder_angles"][:cfg["late_page_after_encoder_pulse"]])
    op_errors=[frobenius_units(x,y) for x,y in zip((birth,cycle),target_maps())]
    assert max(op_errors) < 10**19  # norm < 10^-11 on the full shell
    photo=float(Fraction(cfg["heat_excited_probability"]))
    args=[midpoint(x) for x in (birth,cycle,early)]
    clean=holdout(*args,False,photo)
    logged=holdout(*args,True,photo)
    assert abs(clean["positive_heat_and_encoded_Bell"]-photo)<1e-10
    return rounded({"isolated_single_to_double_edges":generators(),
                    "zero_to_single_edges":3,"so7_dimension":21,
                    "birth_error_upper_units_1e_minus_30":op_errors[0],
                    "cycle_error_upper_units_1e_minus_30":op_errors[1],
                    "birth_total_absolute_angle":sum(abs(float(s)) for s in cfg["birth_angles"]),
                    "cycle_total_absolute_angle":sum(abs(float(s)) for s in cfg["encoder_angles"]),
                    "no_midpoint_page":clean,"midpoint_bank_page_sealed":logged,
                    "joint_probability_bounds_units_1e_minus_10":{
                        name:certified_joint(birth,cycle,early,flag,Fraction(cfg["heat_excited_probability"]))
                        for name,flag in (("no_page",False),("sealed",True))}})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=(json.dumps(run(),indent=2,sort_keys=True)+"\n").encode()
    path=HERE/"results.json"
    if args.check:
        if path.read_bytes()!=output:
            raise SystemExit("saved results differ")
    else:
        path.write_bytes(output)
    print(hashlib.sha256(output).hexdigest()[:12])
