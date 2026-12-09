"""Physical contact echoes on every spin occupation; endpoint-colour and finite-battery histories."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PI=math.pi
ANGLES=[PI/4,PI/3,PI/4]
EDGES=[(0,3,1,4),(1,5,2,6),(2,7,0,8)]
INITIAL=(0,-1,-1,-1,1,-1,2,-1,3)


def echo(theta):
    z=np.diag([1,1,-1,-1])
    swap=np.eye(4)[[0,2,1,3]]
    allbits=np.arange(1<<16)
    bits=np.array([(allbits>>j)&1 for j in range(16)])
    signs=np.tile(np.repeat([1,-1],4),2)
    physical=np.ones(len(allbits),complex)
    for sign in (1,-1):
        angle=theta/4 if sign==1 else PI-theta/4
        u=np.eye(4)+.5*np.expm1(1j*angle)*(np.eye(4)-swap)
        complete=u@z@u@z
        expected=np.array([1,np.exp(1j*angle),np.exp(1j*angle),1])
        np.testing.assert_allclose(complete,np.diag(expected),atol=9e-15)
        for i,j in itertools.product(range(8),range(8,16)):
            if signs[i]*signs[j]==sign:
                physical*=np.diag(complete)[2*bits[i]+bits[j]]
    za=signs[:8]@bits[:8]
    zb=signs[8:]@bits[8:]
    residue=max(abs(physical-np.exp(-.5j*theta*za*zb)))
    assert residue<7e-14
    return residue


def links(s):
    return tuple(s[i]>=0 for i in (3,5,7))


def apply_edge(state,j,reverse,harmonic):
    out={}
    def add(s,a):
        out[s]=out.get(s,0j)+a
    ma,ha,mb,hb=EDGES[j]
    for s,a in state.items():
        na=(s[ma]>=0)+(s[ha]>=0)
        nb=(s[mb]>=0)+(s[hb]>=0)
        if na!=1 or nb!=1 or (s[ha]>=0)==(s[hb]>=0):
            # Includes the source with two occupants facing a vacant receiving endpoint.
            assert na==0 or nb==0 or (na==nb==1)
            add(s,a)
            continue
        target=list(s)
        target[ma],target[ha]=target[ha],target[ma]
        target[mb],target[hb]=target[hb],target[mb]
        target=tuple(target)
        n=5-min(sum(links(s)),sum(links(target)))
        angle=ANGLES[j]*(math.sqrt(n/5) if harmonic else 1)*(-1 if reverse else 1)
        add(s,math.cos(angle)*a)
        add(target,-1j*math.sin(angle)*a)
    return out


def circuit(harmonic):
    state={INITIAL:1}
    for j in range(3):
        state=apply_edge(state,j,False,harmonic)
    assert abs(sum(abs(a)**2 for a in state.values())-1)<1e-14
    branch=next(s for s in state if s[7]>=0)
    p=abs(state[branch])**2
    assert branch[0]==3 and branch[3]==0 and branch[5]==1 and branch[7]==2
    expected=math.prod(math.sin(t*(math.sqrt((5-j)/5) if harmonic else 1))**2
                       for j,t in enumerate(ANGLES))
    assert abs(expected-p)<1e-14
    ret={}
    for angle in (0,PI/2,PI):
        through={s:(np.exp(1j*angle) if s[7]>=0 else 1)*a for s,a in state.items()}
        for j in (2,1,0): through=apply_edge(through,j,True,harmonic)
        # The initial occupation pattern cannot return with a different owner permutation.
        assert all(s==INITIAL or tuple(v>=0 for v in s)!=tuple(v>=0 for v in INITIAL) or abs(a)<1e-12
                   for s,a in through.items())
        result=abs(through[INITIAL])**2
        assert abs(result-abs(1-p+p*np.exp(1j*angle))**2)<8e-15
        ret[str(angle)]=result
    weights=sorted(((sum(links(s)),abs(a)**2) for s,a in state.items()))
    assert all(0<=5-j<=10 for j,_ in weights)
    return dict(branch_probabilities=[v for _,v in weights],mean_field_energy=sum(j*v/8 for j,v in weights),
                unchanged_return=ret,ca_bit_dephased=p**2+(1-p)**2,
                all_three_bits_dephased=sum(v*v for _,v in weights),
                flipped_and_A_matter_new_partner=p,
                flipped_and_A_matter_old_partner=p/9)


def compute():
    return dict(shift_battery=circuit(False),harmonic_battery=circuit(True),
                echo_max_residual=max(echo(t) for t in sorted(set(ANGLES))))


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    else: np.testing.assert_allclose(a,b,rtol=2e-12,atol=2e-13)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    dst=HERE/"independent_results.json"
    out=compute()
    if p.parse_args().check:
        compare(out,json.loads(dst.read_text(encoding="utf8")))
        print("2990 all 65536 echo occupations, partner-resolved triangle and finite source verified")
    else:
        dst.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
