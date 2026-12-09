"""Assemble physical positive square-cell spring energies, then test interface modes."""
import json
import math
import sys
from pathlib import Path

import numpy as np


K,M=1.,1.
UPPER,LOWER=.75,-.45
J=np.array([[0.,1.],[-1.,0.]])
I2=np.eye(2)


def cell(lam):
    # Vertices in counter-clockwise order: 00,10,11,01.
    d1=np.hstack((-I2,0*I2,I2,0*I2))
    d2=np.hstack((0*I2,-I2,0*I2,I2))
    d3=np.hstack((I2,-I2,I2,-I2))
    plus,minus=d1+J@d2,d1-J@d2
    return ((K+lam)/4*(plus.T@plus)+(K-lam)/4*(minus.T@minus)+K/2*(d3.T@d3))


def assembled(b,k):
    n=2*b-1
    size=2*n
    H=np.zeros((size,size),complex)
    e=np.exp(1j*k)
    L=np.vstack((np.hstack((I2,0*I2)),np.hstack((e*I2,0*I2)),
                 np.hstack((0*I2,e*I2)),np.hstack((0*I2,I2))))
    for j in range(-b,b):
        nodes=[p for p in [j,j+1] if -b<p<b]
        local=[d for y in nodes for d in [2*(y-j),2*(y-j)+1]]
        glob=[d for y in nodes for d in [2*(y+b-1),2*(y+b-1)+1]]
        D=L.conj().T@cell(UPPER if j>=0 else LOWER)@L
        H[np.ix_(glob,glob)]+=D[np.ix_(local,local)]
    return H


def sample(b,k):
    H=assembled(b,k)
    bottom=K*4*math.sin(k/2)**2
    top=bottom+4*K
    packets=[]
    for s in [1,-1]:
        mode=np.array([1,1j*s])/math.sqrt(2)
        P=np.kron(np.eye(2*b-1),mode[:,None])
        h=P.conj().T@H@P
        expected=np.diag(np.full(2*b-1,bottom+2*K))
        expected+=np.diag(np.full(2*b-2,-K),1)+np.diag(np.full(2*b-2,-K),-1)
        expected[b-1,b-1]-=s*(UPPER-LOWER)*math.sin(k)
        np.testing.assert_allclose(h,expected,atol=1e-14)
        np.testing.assert_allclose(H@P,P@h,atol=1e-14)
        levels,V=np.linalg.eigh(h)
        assert min(levels)>0
        below,above=levels[0]<bottom,levels[-1]>top
        allowed=b*abs((UPPER-LOWER)*math.sin(k))>2*K
        assert bool(below)==bool(allowed and s*math.sin(k)>0)
        assert bool(above)==bool(allowed and s*math.sin(k)<0)
        index=0 if s*math.sin(k)>0 else -1
        value=levels[index]
        if below or above:
            alpha=math.acosh(abs(value-bottom-2*K)/(2*K))
            np.testing.assert_allclose(2*K*math.sinh(alpha)/math.tanh(b*alpha),
                                       abs((UPPER-LOWER)*math.sin(k)),rtol=3e-12)
        else:
            alpha=None
        packets.append({"s":s,"selected_frequency":float(math.sqrt(value/M)),
                        "below_bulk":bool(below),"above_bulk":bool(above),"decay_alpha":alpha,
                        "interface_force_overlap_squared":float(abs(V[b-1,index])**2)})
    z=(UPPER-LOWER)/(2*K)
    C=math.sqrt(1+(z*math.sin(k))**2)
    om=math.sqrt((bottom+2*K-2*K*C)/M)
    return {"half_width":b,"k":k,"infinite_bulk_frequency_edges":[math.sqrt(bottom/M),math.sqrt(top/M)],
            "infinite_low":om,"infinite_high":math.sqrt((top+2*K*(C-1))/M),
            "infinite_low_group_velocity":K*math.sin(k)*(1-z*z*math.cos(k)/C)/(M*om),
            "finite":packets}


def compute():
    for lam in [UPPER,LOWER]:
        eigen=np.linalg.eigvalsh(cell(lam))
        assert min(eigen)>-1e-13 and sum(eigen>1e-12)==6
    return {"K":K,"M":M,"upper":UPPER,"lower":LOWER,
            "long_wave_interface_speed":math.sqrt(K/M*(1-((UPPER-LOWER)/(2*K))**2)),
            "samples":[sample(b,k) for b,k in [(6,math.pi/16),(16,math.pi/16),(6,math.pi/4),
                                               (16,math.pi/4),(16,-math.pi/4),(32,math.pi/4)]]}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if a is None: return b is None
    return bool(np.isclose(a,b,rtol=3e-11,atol=3e-12))


if __name__=="__main__":
    data=compute()
    out=Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert equal(data,json.loads(out.read_text(encoding="utf-8")))
        print("3632 independent OK: positive physical cells, reciprocity, two band edges and finite strip")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
