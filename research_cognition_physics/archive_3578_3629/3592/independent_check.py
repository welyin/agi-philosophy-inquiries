"""Single-face interferometry and finite-wavelength bands on patterned tori."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def gates(shape,pattern,a,k):
    nx,ny=shape
    n=nx*ny
    axes=a*np.array([[1.,0.],[.5,math.sqrt(3)/2]])
    def site(i,j):
        return (i%nx)+nx*(j%ny)
    def phase(di,dj):
        return np.exp(1j*(np.array([di,dj])@axes)@k)
    B=np.zeros((3*n,n),complex)
    C=np.zeros((2*n,3*n),complex)
    w=np.ones(3*n)
    gain=np.zeros(2*n)
    for j in range(ny):
        for i in range(nx):
            v=site(i,j)
            w[3*v]=.25 if (i if pattern=="column" else j)%2==0 else 1.
            for t,(di,dj) in enumerate([(1,0),(0,1),(-1,1)]):
                e=3*v+t
                B[e,v]-=math.sqrt(w[e])
                B[e,site(i+di,j+dj)]+=math.sqrt(w[e])*phase(di,dj)
    loops=(((0,0,0,1),(1,0,2,1),(0,0,1,-1)),
           ((1,0,1,1),(0,1,0,-1),(1,0,2,-1)))
    for j in range(ny):
        for i in range(nx):
            for parity,loop in enumerate(loops):
                f=2*site(i,j)+parity
                weights=[w[3*site(i+di,j+dj)+t] for di,dj,t,_ in loop]
                gain[f]=math.sqrt(2*(weights[0]*weights[1]+weights[1]*weights[2]+weights[2]*weights[0]))
                for di,dj,t,sign in loop:
                    e=3*site(i+di,j+dj)+t
                    C[f,e]=sign*phase(di,dj)*gain[f]/math.sqrt(w[e])
    assert np.max(abs(C@B))<2e-14
    return B,C,gain


def time_response(shape,pattern,a):
    _,C,gain=gates(shape,pattern,a,np.zeros(2))
    L=(C@C.conj().T).real
    values,vectors=np.linalg.eigh(L)
    assert abs(values[0])<1e-12 and values[1]>1e-3
    values[0]=0.
    f=0
    freq=np.sqrt(values)
    spectral_weight=abs(vectors[f])**2
    weak=gain**2<4.
    assert np.max(abs(L.diagonal()-18.))<1e-12
    assert np.max(abs(L@(1/gain)))<1e-12
    pick=int(np.flatnonzero(~weak)[0])
    zero=[spectral_weight[0],abs(vectors[pick,0])**2]
    np.testing.assert_allclose(zero,[1/gain[f]**2,1/gain[pick]**2]/np.sum(1/gain**2))
    rows=[]
    for t in [.25,.6,1.,1.8]:
        amp=spectral_weight@np.cos(t*freq)
        p_faces=spectral_weight@np.cos(t*freq)**2
        rows.append(dict(t=t,return_real=amp,return_probability=amp**2,all_face_probability=p_faces,
                         all_edge_probability=1-p_faces,ramsey_plus=(1+amp)/2))
    return dict(central_moments_2_4=[L[f,f],L[f]@L[:,f]],zero_line_weight_weak_strong=zero,records=rows)


def compute():
    a=json.loads((HERE/"../3578/results.json").read_bytes())["selected_spacing_in_s"]
    answer={}
    for pattern,speed in [("row",math.sqrt(8/9)),("column",math.sqrt(26/27))]:
        rows=[]
        for norm in [.008,.04,.20,.45]:
            ratios=[]
            for direction in np.array([[1.,0.],[0.,1.],[1.,1.]]) :
                k=norm*direction/np.linalg.norm(direction)
                B,C,_=gates((2,2),pattern,a,k)
                # Positive singular values of the full chiral exchange; no cell corrector.
                node=np.linalg.svd(B,compute_uv=False)[-1]
                face=np.linalg.svd(C,compute_uv=False)[-1]
                ratios.append(face/node)
                if norm==.008:
                    assert abs(face/node-speed)<1e-5
            rows.append(dict(k_physical=norm,face_over_node_frequency_x_y_diagonal=ratios,
                             directional_span=max(ratios)-min(ratios)))
        answer[pattern]=dict(acoustic_speed_ratio=speed,finite_bands=rows,
                             localized_pulse=time_response((8,6),pattern,a))
    assert abs(answer["row"]["localized_pulse"]["central_moments_2_4"][1]-504)<1e-10
    assert abs(answer["column"]["localized_pulse"]["central_moments_2_4"][1]-495)<1e-10
    return answer


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            check(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-12)


if __name__=="__main__":
    data=compute()
    out=HERE/"independent_results.json"
    if "--check" in sys.argv:
        check(data,json.loads(out.read_bytes()))
        print("3592 independent checks passed")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
