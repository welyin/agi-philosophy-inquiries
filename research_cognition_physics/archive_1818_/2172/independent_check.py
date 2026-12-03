"""Fixed total energy, physical two-child trigger, and a late battery delay."""
import argparse
import cmath
import hashlib
import json
from math import cos, pi, sin, sqrt
from pathlib import Path

HERE=Path(__file__).resolve().parent
Q=1/sqrt(2)
P=.25
TOTAL=2
BASIS=[(i,TOTAL-i.bit_count()) for i in range(8) if 0<=TOTAL-i.bit_count()<=2]


def ray():
    return [0j]*len(BASIS)


def ket(i):
    vec=ray()
    vec[BASIS.index((i,TOTAL-i.bit_count()))]=1
    return vec


def add(*terms):
    return [sum(a*v[i] for a,v in terms) for i in range(len(BASIS))]


def dot(a,b):
    return sum(x.conjugate()*y for x,y in zip(a,b))


def exchange(v,a,b):
    x,y=dot(a,v),dot(b,v)
    return add((1,v),(y-x,a),(x-y,b))


def elementary(v,gate):
    out=ray()
    for (i,level),amp in zip(BASIS,v):
        if abs(amp)==0:
            continue
        assert not i&1
        s,r=(i>>2)&1,(i>>1)&1
        if gate=="RtoS":
            steps=[(1,s^r,r)]
        elif gate=="Ry":
            steps=[(Q if s==0 else -Q,0,r),(Q,1,r)]
        else:
            steps=[(1,s,r^s)]
        for coeff,ss,rr in steps:
            j=4*ss+2*rr
            new_level=level+i.bit_count()-j.bit_count()
            out[BASIS.index((j,new_level))]+=coeff*amp
    return out


def V(v):
    for gate in ("RtoS","Ry","StoR"):
        v=elementary(v,gate)
    return v


E0=add((Q,ket(0)),(Q,ket(6)))
EM=add((Q,ket(0)),(-Q,ket(6)))
E1=add((Q,ket(4)),(-Q,ket(2)))
D0=E1
D1=add((1/sqrt(6),ket(4)),(1/sqrt(6),ket(2)),(-2/sqrt(6),ket(1)))
BRIGHT=add(*[(1/sqrt(3),ket(i)) for i in (4,2,1)])


def unload(v):
    # E0 -> D0=E1 -> D1 -> E0, EM <-> BRIGHT.
    for a,b in ((D0,D1),(E0,D0),(EM,BRIGHT)):
        v=exchange(v,a,b)
    return v


def delayed(v,phi):
    return [amp*cmath.exp(-1j*phi*n) for amp,(_,n) in zip(v,BASIS)]


def trigger(v,dressed):
    overlap=0j
    for (i,level),amp in zip(BASIS,v):
        if not amp:
            continue
        target=i^6
        sign=1 if ((i>>2)^(i>>1))&1 else -1
        n=TOTAL-target.bit_count() if dressed else level
        if (target,n) in BASIS:
            overlap+=v[BASIS.index((target,n))].conjugate()*sign*amp
    return (1-overlap.real)/2


def ladder_norm(v,up):
    acc=[0j]*8
    for (i,n),amp in zip(BASIS,v):
        if abs(amp)<1e-12:
            continue
        assert n==1
        for bit in (1,2,4):
            if bool(i&bit)!=up:
                acc[i^bit]+=amp
    return sqrt(sum(abs(a)**2 for a in acc))


def test_phase(phi):
    out=[unload(delayed(e,phi)) for e in (E0,E1)]
    lo=[dot(D0,out[0]),dot(D1,out[1])]
    bright=[dot(BRIGHT,v) for v in out]
    assert all(abs(dot(v,v)-1)<1e-13 for v in out)
    bright_p=sum(abs(z)**2 for z in bright)/2
    active_p=sum(abs(z)**2 for z in lo)/2
    assert abs(bright_p+active_p-1)<1e-13
    amp_dark=sin(pi/2*ladder_norm(D0,True))
    amp_bright=sin(pi/2*ladder_norm(BRIGHT,True))
    absorb=P*(active_p*amp_dark**2+bright_p*amp_bright**2)
    release=(1-P)*bright_p*sin(pi/2*ladder_norm(BRIGHT,False))**2
    bell_absorb=P*amp_dark**2*abs(sum(lo))**2/4
    assert abs((2*bell_absorb-absorb)/P-cos(phi))<2e-13
    return [round(x,10) for x in (bright_p,absorb,release,bell_absorb)]


def calculate():
    all_two=[V(ket(i)) for i in (0,2,4,6)]
    assert all(abs(dot(x,y)-(i==j))<1e-13 for i,x in enumerate(all_two) for j,y in enumerate(all_two))
    assert abs(dot(E0,V(ket(0)))-1)<1e-13 and abs(dot(E1,V(ket(2)))-1)<1e-13
    double=V(V(ket(0)))
    assert all(abs(double[BASIS.index((i,2-i.bit_count()))]-.5)<1e-13 for i in (0,2,4,6))
    prob=[sum(abs(x)**2 for x,(_,m) in zip(double,BASIS) if m==n) for n in range(3)]
    u=[unload(ket(i)) for i,_ in BASIS]
    assert all(abs(dot(x,y)-(i==j))<1e-13 for i,x in enumerate(u) for j,y in enumerate(u))
    for e,d in ((E0,D0),(E1,D1),(EM,BRIGHT)):
        assert abs(dot(unload(e),d)-1)<1e-13
    assert all(abs(ladder_norm(v,True)-1)<1e-12 and ladder_norm(v,False)<1e-12 for v in (D0,D1))
    return {"fixed_shell_dimension_three_spins_battery":len(BASIS),
            "two_V_battery_populations":[round(p,10) for p in prob],
            "two_V_free_pair_overlap_with_bare_plus_plus":round(sum(p*p for p in prob),10),
            "E0_E1_dressed_trigger":[round(trigger(v,True),10) for v in (E0,E1)],
            "E0_E1_bare_trigger":[round(trigger(v,False),10) for v in (E0,E1)],
            "columns":["bright_population","heated_one","released_one","heated_and_logical_partner_bell"],
            "late_battery_phase_pi_units":{
                str(f):test_phase(f*pi) for f in (0,.25,.5,1,1.5)},
            "bare_independent_covariant_partner_conditional_fidelity_cap":.5}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    check=p.parse_args().check
    result=calculate()
    text=json.dumps(result,indent=2)+"\n"
    target=HERE/"independent_results.json"
    if check:
        if json.loads(target.read_text(encoding="utf8"))!=result:
            raise SystemExit("independent result mismatch")
        print("2172 independent OK",hashlib.sha256(text.encode()).hexdigest()[:12])
    else:
        target.write_text(text,encoding="utf8")
