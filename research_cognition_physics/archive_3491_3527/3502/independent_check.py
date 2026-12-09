"""Electrical distinction between statically equivalent charged relay embeddings."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE.parent/"3497"/"inputs.json").read_text(encoding="utf8"))
X=np.array([[0,1],[1,0]])
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1.,-1.])
I=np.eye(2)
BETA=np.kron(Z,I)
ALPHA=np.array([np.kron(X,mat) for mat in [X,Y,Z]])
D=float(P["detunings"][0])


def even_matrix(k,m):
    n=len(k)
    h=np.zeros((n,8,8),complex)
    h[:,:4,:4] = m*BETA + np.einsum("ni,ijk->njk",np.sin(k),ALPHA)
    h[:,4:,4:] = -D*BETA
    v=np.sqrt(D*np.sum(1-np.cos(k),axis=1))
    h[:,:4,4:]=h[:,4:,:4]=v[:,None,None]*np.eye(4)
    return h


def coefficient(k,m):
    energies,v=np.linalg.eigh(even_matrix(k,m))
    # The odd sector has fixed bare energy +/-D for every old auxiliary orbital.
    a=np.sum(abs(v[:,6:8,:4])**2,axis=1)
    b=np.sum(abs(v[:,4:6,4:8])**2,axis=1)
    s=np.hstack([D-energies[:,:4],D+energies[:,4:8]])
    weights=np.hstack([a,b])
    box_time=.31
    return np.stack([np.sum(2*weights/s,axis=1),
                     np.sum(2*weights*s/(s*s-1),axis=1),
                     np.sum(4*weights*np.sin(s*box_time/2)**2/s,axis=1)],axis=-1)


def real_holdout(m):
    k=np.array([[.63,.77,1.08]])
    h=np.zeros((12,12),complex)
    h[:8,:8]=even_matrix(k,m)[0]
    h[8:,8:]=-D*BETA
    dip=np.zeros_like(h)
    dip[4:8,8:]=dip[8:,4:8]=np.eye(4)
    e=np.linalg.eigvalsh(h)
    base=np.sum(e[:6])
    def even_energy(field):
        a=np.sum(np.linalg.eigvalsh(h-field*dip)[:6])
        b=np.sum(np.linalg.eigvalsh(h+field*dip)[:6])
        return (2*base-a-b)/(field*field)
    first,second=even_energy(.02),even_energy(.01)
    extrapolated=(4*second-first)/3
    exact=coefficient(k,m)[0,0]
    assert abs(extrapolated-exact)<2e-8
    return {"analytic":round(float(exact),9),"actual_paired_sites":round(float(extrapolated),7)}


def bulk(n,m):
    axis=(np.arange(n//2)+.5)*2*np.pi/n
    points=np.stack(np.meshgrid(axis,axis,axis,indexing="ij"),axis=-1).reshape(-1,3)
    return sum(np.sum(coefficient(batch,m),axis=0)
               for batch in np.array_split(points,max(1,len(points)//512)))/len(points)


def get_results():
    d=.35
    data=[]
    for m in (.25,.50,.80):
        coarse, fine=bulk(32,m),bulk(64,m)
        assert np.max(abs(coarse-fine))<2e-6
        data.append({"m":m, "per_squared_arm_length":np.round(fine,9).tolist(),
                     "additional_y_susceptibility":round(float(fine[0]*d*d),9),
                     "same_x_increment":0,"actual_dipole_test":real_holdout(m)})
    return {"gap":D,"offset":d,"field_work_window":.31,"ac_angular_frequency":1.0,
            "columns":["static","ac_below_odd_threshold","rectangular_pulse_work"],"rows":data}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    data=get_results()
    path=HERE/"independent_results.json"
    if check:
        assert data==json.loads(path.read_text(encoding="utf8"))
        print("3502 auxiliary-position electric readout verified")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
