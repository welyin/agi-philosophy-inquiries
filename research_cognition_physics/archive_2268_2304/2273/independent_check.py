"""Covariant channels via even-spin Choi space, without the isometry assumption."""
import argparse
import cmath
from fractions import Fraction as Q
import hashlib
import itertools
import json
import math
from pathlib import Path


def spectra(r):
    n=2*r
    words=[w for w in range(1<<n) if w.bit_count()==r]
    start=sum(1<<i for i in range(0,n,2))
    neighbors={w:[w^(1<<a)^(1<<b) for a in range(n) for b in range(n)
                  if ((w>>a)&1)==1 and ((w>>b)&1)==0] for w in words}
    projections=[]
    scores=[]
    for spin in range(r+1):
        vector={w:Q(w==start) for w in words}
        for other in range(r+1):
            if other==spin:
                continue
            a=other*(other+1)
            den=spin*(spin+1)-a
            vector={w:((r-a)*v+sum(vector[z] for z in neighbors[w]))/den
                    for w,v in vector.items()}
        p=vector[start]
        dim=math.comb(n,r-spin)-(math.comb(n,r-spin-1) if spin<r else 0)
        assert p==Q(dim,len(words)) and sum(x*x for x in vector.values())==p
        assert all(vector[(1<<n)-1-w]==(-1)**(r+spin)*v for w,v in vector.items())
        projections.append((p,vector))
        scores.append(2*p/(2*spin+1))
    assert all(a>b for a,b in zip(scores,scores[1:]))
    assert scores[0]-scores[1]==Q(4,(r+1)*(r+2))
    return start,projections,scores


def outer_sum(matrix, v, weight):
    for i, a in enumerate(v):
        for j, b in enumerate(v):
            matrix[i][j]+=weight*a*b.conjugate()


def lift(v, direction, count):
    out=[0j]*len(v)
    for w,a in enumerate(v):
        for b in range(count):
            if (w>>b)&1 == direction:
                out[w^(1<<b)]+=a
    return out


def normalize(v):
    norm=math.sqrt(sum(abs(x)**2 for x in v))
    return [x/norm for x in v]


def rotate_word(w, count, mu, phi):
    c,s=math.sqrt((1+mu)/2),math.sqrt((1-mu)/2)
    u=[[cmath.exp(-.5j*phi)*c,-cmath.exp(-.5j*phi)*s],
       [cmath.exp(.5j*phi)*s,cmath.exp(.5j*phi)*c]]
    return [math.prod(u[k>>b&1][w>>b&1] for b in range(count)) for k in range(1<<count)]


def fifteen_axes(start,projections):
    def zero():
        return [[0j]*16 for _ in range(16)]
    word, partner=zero(),zero()
    for mu,weight in [(-math.sqrt(.6),5/18),(0,4/9),(math.sqrt(.6),5/18)]:
        for j in range(5):
            phi=2*math.pi*j/5
            v=rotate_word(start,4,mu,phi)
            u=rotate_word(15-start,4,mu,phi)
            outer_sum(word,v,2*weight/5)
            outer_sum(partner,[(a-b)/math.sqrt(2) for a,b in zip(v,u)],weight/5)
    theory_w,theory_p=zero(),zero()
    for spin,(p,vec) in enumerate(projections):
        mid=normalize([float(vec.get(w,0)) for w in range(16)])
        multiplet=[mid]
        for direction in (0,1):
            v=mid
            for _ in range(spin):
                v=normalize(lift(v,direction,4))
                multiplet.append(v)
        for v in multiplet:
            outer_sum(theory_w,v,float(2*p/(2*spin+1)))
            if spin%2==1:
                outer_sum(theory_p,v,float(2*p/(2*spin+1)))
    for a,b in [(word,theory_w),(partner,theory_p)]:
        assert max(abs(a[i][j]-b[i][j]) for i in range(16) for j in range(16))<1e-12


def pulse(v, i, j, angle):
    out={}
    for word,a in v.items():
        twin=list(word)
        twin[i],twin[j]=twin[j],twin[i]
        twin=tuple(twin)
        out[word]=out.get(word,0)+math.cos(angle)*a
        out[twin]=out.get(twin,0)-1j*math.sin(angle)*a
    return out


def material():
    angle=math.asin(1/math.sqrt(3))
    columns=[]
    for signal in (0,1):
        v={(signal,0,1):1/math.sqrt(2),(signal,1,0):-1/math.sqrt(2)}
        v=pulse(pulse(v,0,1,angle),1,2,-angle)
        columns.append(v)
        assert abs(sum(abs(a)**2 for a in v.values())-1)<1e-12
    plus,minus=columns[0][(0,0,1)],columns[1][(1,1,0)]
    assert abs(plus+minus)<1e-12
    assert abs(abs(plus)**2-2/3)<1e-12
    return angle


def results():
    rows=[]
    for m in (1,2,3,4):
        start,projections,scores=spectra(m+1)
        if m==1:
            fifteen_axes(start,projections)
        allowed_fidelities=[x if j%2==m%2 else Q(0) for j,x in enumerate(scores)]
        rows.append({"leaves":2*m+1,"word_scores_by_spin":[str(x) for x in scores],
                     "raw_partner_scores_by_spin":[str(x) for x in allowed_fidelities],
                     "max_fixed_raw_partner":str(max(allowed_fidelities)),
                     "stability_denominator":str(scores[0]-scores[1])})
    return {"rows":rows, "three_leaf_exchange_angle_rad":round(material(),12),
            "three_leaf_mixture_half_each_word_and_raw_partner":["1/2","1/6"],
            "three_leaf_blind_joint_test_limit_for_equal_setting_priors":"1/3",
            "independent_15_physical_axes_check":"both 16 by 16 operators equal analytic twirls"}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(results(),indent=2,ensure_ascii=False)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes()!=raw:
            raise SystemExit("independent results differ")
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
