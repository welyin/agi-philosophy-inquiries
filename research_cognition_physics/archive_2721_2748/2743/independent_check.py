"""Independent piecewise optical action and Ricci calculation for round 2743."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def action_geometry():
    gs=np.array([[[1.4,.22],[.22,.85]],[[1.1,-.18],[-.18,1.25]],
                 [[.8,.09],[.09,1.65]]])
    weights=np.array([.25,.40,.35])
    win=0.8
    # y_i is each segment's transverse displacement.
    # Minimize sum y_i^T G_i y_i / dt_i at fixed sum y_i.
    block=np.zeros((6,6))
    link=np.tile(np.eye(2),(1,3))
    for j,g in enumerate(gs):
        block[2*j:2*j+2,2*j:2*j+2]=g/(weights[j]*win)
    kkt=np.block([[block,link.T],[link,np.zeros((2,2))]])
    dirs=np.array([[1,0],[0,1],[1,1],[1,-1]],float)
    dirs/=np.linalg.norm(dirs,axis=1)[:,None]
    q=[]
    for normal in dirs:
        sol=np.linalg.solve(kkt,np.r_[np.zeros(6),normal])[:6]
        action=sol@block@sol
        radius=np.sqrt(win/action)
        q.append((win/radius)**2)
    assert abs(q[0]+q[1]-q[2]-q[3])<1e-12
    average=sum(w*np.linalg.inv(g) for w,g in zip(weights,gs))
    pred=np.einsum("ki,ij,kj->k",dirs,np.linalg.inv(average),dirs)
    assert np.max(abs(pred-q))<1e-12
    return [round(float(v),9) for v in q]


def scale_factor_ricci(n,amplitude=0.31):
    x=(np.arange(6144)+0.5)/6144
    wt=2*np.pi*n
    s,c=np.sin(wt*x),np.cos(wt*x)
    w=amplitude*s**3
    wp=3*amplitude*wt*s**2*c
    wpp=3*amplitude*wt**2*(2*s*c**2-s**3)
    ricci=np.zeros(len(x))
    optical=np.zeros(len(x))
    for sign in [-1,1]:
        scale=1+sign*w
        length=scale**(-0.5)
        second=0.75*scale**(-2.5)*wp**2-0.5*scale**(-1.5)*sign*wpp
        ricci-=second/length
        optical+=(wp/(2*scale))**2
    assert abs(float(np.mean(ricci+optical)))<2e-10
    assert abs(float(np.mean(w)))<1e-13
    return float(np.mean(ricci))


def half_window():
    # A quadratic saturates the actual center-value M2*h^2/6 estimate.
    a=np.array([[1.8,.3],[.3,1.4]])
    b=np.array([[.23,-.11],[-.11,-.12]])
    c=np.array([[.5,.36],[.36,-.2]])
    h=0.19
    m2=np.linalg.norm(c,2)
    left=a-h*b/2+h*h*c/6
    right=a+h*b/2+h*h*c/6
    assert abs(np.linalg.norm((left+right)/2-a,2)-m2*h*h/6)<1e-13
    assert np.linalg.norm((right-left)/h-b,2)<1e-13
    return round(float(np.linalg.norm((left+right)/2-a,2)),9)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    samples={n:scale_factor_ricci(n) for n in (1,3,7)}
    assert samples[1]<0
    assert all(abs(v/n**2-samples[1])<1e-12 for n,v in samples.items())
    result={"round":2743,"direction_actions":action_geometry(),"quadratic_center_error":half_window(),
            "integrated_ricci_by_frequency":{str(k):round(v,8) for k,v in samples.items()}}
    data=(json.dumps(result,indent=2)+"\n").encode()
    p=HERE/"independent_results.json"
    if args.check:
        assert p.read_bytes()==data
    else:
        with p.open("xb") as f:
            f.write(data)
    print("2743 independent verified",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
