"""Eight physical spins, two three-state partners, alternate bridge and cross-wired block return."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
GAMMA=.04*2*math.pi/(1+math.sqrt(.96))
ROWS=np.arange(256)
H=np.array([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]]).T/2
MAX_ETA=np.array([3,-1,-1,-1])/(2*math.sqrt(3))


def subspaces():
    upper=np.zeros((16,3),complex)
    upper[[1,2,4,8]]=H
    lower=np.zeros((16,16))
    for n in range(16):
        for i in range(4):
            if not n&(1<<i): lower[n|(1<<i),n]=1.
    middle=lower@upper/math.sqrt(2)
    bottom=lower@middle/math.sqrt(2)
    return upper,middle,bottom


CODE=subspaces()
EIGHT=np.stack([np.kron(CODE[0][:,j],CODE[0][:,i])/3
                for i in range(3) for j in range(3)],axis=1)


def apply_spin(psi,i,g):
    a=ROWS[(ROWS&(1<<i))==0]
    b=a|(1<<i)
    out=psi.copy()
    out[a]=g[0,0]*psi[a]+g[0,1]*psi[b]
    out[b]=g[1,0]*psi[a]+g[1,1]*psi[b]
    return out


def swap(psi,i,g=None):
    bit=((ROWS>>i)^(ROWS>>(i+1)))&1
    out=psi[ROWS^(bit<<i)^(bit<<(i+1))]
    if g is not None:
        out=apply_spin(apply_spin(out,i,g),i+1,g.conj().T)
    return out


def route(target):
    """Destination list of original physical tokens; nearest-neighbour closed charge cycles."""
    actual=list(range(8))
    word=[]
    for dst,token in enumerate(target):
        src=actual.index(token)
        for k in range(src-1,dst-1,-1):
            word.append(k)
            actual[k],actual[k+1]=actual[k+1],actual[k]
    assert actual==target
    return word


NORMAL=route([4,5,6,7,0,1,2,3])
P=[0,2,3,1]
CROSSED=route([4+P.index(i) for i in range(4)]+P)
assert (len(NORMAL),len(CROSSED),NORMAL.count(3))==(16,20,4)


def send(psi,route_word=NORMAL,twisted=(),g=None):
    cross=0
    for k in route_word:
        twist=g if k==3 and cross in twisted else None
        psi=swap(psi,k,twist)
        if k==3: cross+=1
    return psi


def partner(psi):
    tensor=psi.reshape(16,16,3,3)
    a=b=both=0.
    for v in CODE:
        a+=np.linalg.norm(np.einsum("ai,baij->bj",v.conj(),tensor))**2/3
        b+=np.linalg.norm(np.einsum("bj,baij->ai",v.conj(),tensor))**2/3
        for u in CODE:
            both+=abs(np.einsum("ai,bj,baij->",v.conj(),u.conj(),tensor))**2/9
    return dict(AR_multiplicity_return=a,BS_multiplicity_return=b,joint_multiplicity_return=both,
                whole_preparation_return=abs(np.vdot(EIGHT,psi))**2)


def bound(rounds,twists):
    # Deliberately assume even arbitrary deviations can enter all four doublon sectors.
    n=rounds*32*130
    delta=math.pi/130
    duration=n*2*math.pi*(1-delta/math.pi)/32
    state=duration*7e-7+n*(130+7e-7)*1e-9+rounds*6e-5+twists*2e-5
    eps=state+.00015+math.sqrt(math.log(2*6/.01)/(2*1e7))
    return dict(cycles=n,active_duration=duration,single_probability_halfwidth=eps)


def compute():
    g=np.diag(np.exp(1j*np.array([-1,1])*GAMMA/2))
    a=math.pi/4
    gy=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
    one_way=send(EIGHT)
    out={name:partner(send(one_way,r,t,v)) for name,r,t,v in
         [("tree",NORMAL,(),None),("one_z",NORMAL,(0,),g),("all_z",NORMAL,range(4),g),
          ("all_y_90deg",NORMAL,range(4),gy),("crossed_inverse_ports",CROSSED,(),None)]}
    for name in ("tree","all_z","all_y_90deg"):
        np.testing.assert_allclose(out[name]["joint_multiplicity_return"],1,atol=1e-13)
    assert abs(out["all_y_90deg"]["whole_preparation_return"]-1/16)<1e-13
    assert out["crossed_inverse_ports"]["joint_multiplicity_return"]<1e-25
    row={}
    astate=np.zeros(16);astate[[1,2,4,8]]=MAX_ETA
    psi=np.kron(CODE[0][:,0],astate)[:,None]
    u=np.zeros(16);u[[1,2,4,8]]=.5
    for rounds in range(1,5):
        psi=send(send(psi),NORMAL,(0,),g)
        leak=np.linalg.norm(psi.reshape(16,16)@u)**2
        expected=.75*math.sin(rounds*GAMMA/2)**2
        np.testing.assert_allclose(leak,expected,atol=1e-14)
        row[str(rounds)]=dict(leak=leak,continuous_worst_code_singular=math.sqrt(1-expected),
                           budget=bound(rounds,rounds))
    out["repeated_without_intermediate_spin_read"]=row
    return out


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x: compare(x[key],y[key])
    else:
        np.testing.assert_allclose(x,y,rtol=5e-13,atol=2e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    dst=HERE/"independent_results.json"
    nums=compute()
    if parser.parse_args().check:
        compare(nums,json.loads(dst.read_text(encoding="utf8")))
        print("2987 eight spins, two entangled partners and mixed return rails OK")
    else:
        dst.write_text(json.dumps(nums,indent=2)+"\n",encoding="utf8")
