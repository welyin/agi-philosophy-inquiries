"""Sixteen physical CAR states, exact active-bond pulses and site-count interference."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
U=32.
MASKS=[b for b in range(256) if (b&85).bit_count()==3 and (b&170).bit_count()==1]
DOUBLE=np.array([sum(((b>>(2*j))&3)==3 for j in range(4)) for b in MASKS])
SPIN=np.eye(16)[:,[MASKS.index((0x55^(1<<(2*j)))|(1<<(2*j+1))) for j in range(4)]]
E=np.eye(4,dtype=complex)
UNIFORM=np.ones(4)/2
GAMMA=.04*2*math.pi/(1+math.sqrt(.96))


def physical(i,j,theta,twist):
    # Single-particle spin transport G is along i -> j in this function.
    maxangle=math.pi*(1-U/math.sqrt(U**2+16))
    cycles=math.ceil(theta/maxangle)
    gap=U/(1-theta/(cycles*math.pi))
    hop=math.sqrt((gap-U)*(gap+U))/4
    h=np.zeros((16,16),complex)
    for col,b in enumerate(MASKS):
        for sigma in (0,1):
            a,z=2*i+sigma,2*j+sigma
            if b&(1<<a) and not b&(1<<z):
                bit=((1<<z)-1)^((1<<(a+1))-1)
                sign=(-1)**((b&bit).bit_count())
                dest=MASKS.index(b^(1<<a)^(1<<z))
                h[dest,col]=-hop*sign*np.exp(-.5j*twist*(1-2*sigma))
    h=h+h.conj().T+np.diag(U*DOUBLE)
    energies,vectors=np.linalg.eigh(h)
    duration=2*cycles*math.pi/gap
    gate=(vectors*np.exp(-1j*duration*energies))@vectors.conj().T
    ideal_singlet=(E[:,i]-np.exp(1j*twist)*E[:,j])/math.sqrt(2)
    expected=E+np.expm1(1j*theta)*np.outer(ideal_singlet,ideal_singlet.conj())
    np.testing.assert_allclose(gate@SPIN,SPIN@expected,atol=4e-12,rtol=0)
    return gate,cycles,duration


def route(i,j,theta,twist):
    if (i,j)==(0,3) and twist is not None: return [(i,j,theta,twist)]
    # Route the right spin left on the tree; this differs from the main sender's schedule.
    swaps=[(k,k+1,math.pi,0.) for k in range(j-1,i,-1)]
    return swaps+[(i,i+1,theta,0.)]+swaps[::-1]


def backwards(word):
    return [(i,j,2*math.pi-t,g) for i,j,t,g in reversed(word)]


def calc(twist):
    z=(route(0,2,4*math.pi/3,twist)+route(1,3,4*math.pi/3,twist)+
       route(0,3,2*math.pi/3,twist)+route(1,2,2*math.pi/3,twist))
    x=[(2,3,math.pi,0.),(1,2,math.pi,0.)]
    whole=np.eye(16,dtype=complex)
    count=0; duration=0.
    word=backwards(x)+backwards(z)+x+z
    for key in word:
        sub,n,t=physical(*key)
        whole=sub@whole
        count+=n; duration+=t
    out=SPIN.T@whole@SPIN
    leakage=np.linalg.norm(whole@SPIN-SPIN@out,2)
    assert leakage<1e-11
    first,nseed,tseed=physical(0,1,math.pi/2,0.)
    prepared=first@SPIN[:,0]
    undo=np.eye(16,dtype=complex)
    for key in backwards(word):
        sub,_,_=physical(*key)
        undo=sub@undo
    np.testing.assert_allclose(undo@whole@SPIN,SPIN,atol=5e-12,rtol=0.)
    cases={}
    for name,final in (("C",whole@prepared),("reverse",undo@prepared)):
        probabilities=abs(SPIN.T@final)**2
        cases[name]=dict(site_probabilities=probabilities.tolist(),
                         minus_first_second=probabilities[0]-probabilities[1])
    maxloss=1-abs(UNIFORM@out@UNIFORM)**2
    loss_by_rows=np.linalg.norm(UNIFORM@out@(E-np.outer(UNIFORM,UNIFORM)))**2
    assert abs(loss_by_rows-maxloss)<1.e-11
    if twist is None:
        zeta=np.exp(2j*math.pi/3)
        target=zeta*E+(1-zeta)*np.outer(UNIFORM,UNIFORM)
        np.testing.assert_allclose(out,target,atol=9.e-12,rtol=0)
        np.testing.assert_allclose(cases["C"]["minus_first_second"],-math.sqrt(3)/4,atol=5.e-12)
    eps=(duration+tseed)*4.e-7+(count+nseed)*(34+4.e-7)*1.e-9+6.e-5
    if twist is not None:
        eps+=2*abs(math.sin(math.pi/3))*2.e-5
    signed_half=2*eps+3.e-4+math.sqrt(2*math.log(2*6/.01)/1.e7)
    return dict(cycles=count,gate_duration=duration,extra_seed_cycles=nseed,extra_seed_duration=tseed,
                conditional_signed_halfwidth_6_settings=signed_half,
                maximum_S1_to_S2_probability=loss_by_rows,
                localized_unseeded_site_probabilities=(abs(out[:,0])**2).tolist(),internal_reference=cases)


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: compare(x[key],y[key])
    else:
        np.testing.assert_allclose(x,y,rtol=5e-11,atol=1.5e-11)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    dst=HERE/"independent_results.json"
    nums={label:calc(g) for label,g in (("tree",None),("14_forward",GAMMA),("14_reverse",-GAMMA))}
    if p.parse_args().check:
        compare(nums,json.loads(dst.read_text(encoding="utf8")))
        print("2986 full four-fermion pulses, internal-reference sign and curved seam verified")
    else:
        dst.write_text(json.dumps(nums,indent=2)+"\n",encoding="utf8")
