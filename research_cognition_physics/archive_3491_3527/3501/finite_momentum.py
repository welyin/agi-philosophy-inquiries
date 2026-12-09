"""Passive stability of every allowed 3-component displacement in a periodic box."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
N=16
Z=np.diag([1,-1])
X=np.array([[0,1],[1,0]])
Y=np.array([[0,-1j],[1j,0]])
eye=np.eye(2)
alpha=np.stack([np.kron(X,a) for a in (X,Y,Z)])
beta=np.kron(Z,eye)
vertex=1j*beta@alpha[2]


def susceptibility(m,levels,corners):
    k=levels
    sine=np.sin(k)
    w=m+3-np.cos(k).sum(axis=-1)
    energy=np.sqrt(w*w+(sine*sine).sum(axis=-1))
    n=sine/energy[...,None]
    u=w/energy
    directions=(0,1,2)
    rows=[]
    for a in range(N//2+1):
        for b in range(a+1):
            for c in range(b+1):
                shift=(a,b,c)
                n1=np.roll(n,shift,directions)
                u1=np.roll(u,shift,directions)
                e1=np.roll(energy,shift,directions)
                weight=2/(energy+e1)
                isotropic=np.mean(weight*(1+u*u1-(n*n1).sum(axis=-1)))
                tensor=(weight[...,None]*n).reshape(-1,3).T@n1.reshape(-1,3)/N**3
                values=np.linalg.eigvalsh(isotropic*np.eye(3)+tensor+tensor.T)
                rows.append((float(values[-1]),shift))
    maximum,where=max(rows)
    zero=rows[0][0]
    assert where==corners
    return zero,maximum


def independent_checkerboard(k,m,coupling,amplitude):
    """Fold every k and k+(pi,pi,0); average twice the complete reduced zone."""
    def h(p):
        w=m+3-np.sum(np.cos(p),axis=-1)
        return w[:,None,None]*beta+np.einsum("ni,ijk->njk",np.sin(p),alpha)
    p=k.reshape(-1,3)
    blocks=np.zeros((len(p),8,8),complex)
    blocks[:,:4,:4]=h(p)
    blocks[:,4:,4:]=h(p+np.array([np.pi,np.pi,0]))
    blocks[:,:4,4:]=blocks[:,4:,:4]=coupling*amplitude*vertex
    return np.linalg.eigvalsh(blocks)[:,:4].sum(axis=1).mean()/2+amplitude**2/2


def run():
    axis=2*np.pi*np.arange(N)/N
    k=np.stack(np.meshgrid(axis,axis,axis,indexing="ij"),axis=-1)
    data=[]
    for m in (.25,.5,.8):
        zero,worst=susceptibility(m,k,(N//2,N//2,0))
        data.append({"mass":m,"zero":round(zero,10),"max":round(worst,10),
                     "first_threshold":round(1/np.sqrt(worst),10),
                     "uniform_threshold":round(1/np.sqrt(zero),10),
                     "minimum_elastic_eigenvalues":[round(1-g*g*worst,9) for g in (1.30007812,-1.26938742)]})
    m,g=.25,1.325
    e0=independent_checkerboard(k,m,g,0.)
    values=[2*(independent_checkerboard(k,m,g,a)-e0)/a**2 for a in (.004,.002)]
    extrapolated=(4*values[1]-values[0])/3
    exact=1-g*g*data[0]["max"]
    assert abs(extrapolated-exact)<2e-8 and extrapolated<0<1-g*g*data[0]["zero"]
    return {"side":N, "worst_momentum_pi_units":[1,1,0],
            "g_for_comparison":g, "direct_checkerboard_curvature":round(float(extrapolated),7),
            "direct_uniform_prediction":round(1-g*g*data[0]["zero"],8),"rows":data}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=parser.parse_args()
    output=run()
    path=HERE/"finite_momentum_results.json"
    if cfg.check:
        assert json.loads(path.read_text(encoding="utf8"))==output
        print("3501 finite-box displacement stability passed")
    else:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
