"""Real-space gradient and exact checkerboard reversal for the two routed seas."""
import argparse
import json
import math
import os
import runpy
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent


def ports(y):
    n=np.sqrt(y)
    v=1/np.sqrt(1+y)
    return np.array([n*v,n*n*v,n*(n-1)*v/np.sqrt(2),n*(n+1)*v/np.sqrt(2)])


def matrices(t,y):
    factors=ports(y)
    hs=[f[:,None]*t*f[None,:] for f in factors]
    return sum(hs[:3]),hs[-1]


def finite_kernel(shape,angle,j):
    ks=[2*np.pi*(np.arange(side)+.5)/side for side in shape]
    f=lambda k:2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k))
    x,y,z=np.ix_(*[f(k) for k in ks])
    ep=np.sqrt(x*x+y*y+z*z)
    eq=np.roll(ep,-1,axis=0)
    q=2*np.pi/shape[0]
    old=2*np.mean((ep*eq-x*np.roll(x,-1,axis=0)-y*y-z*z)/(ep+eq))+j*(1-np.cos(q))
    part=[2*np.cos(angle)*np.sin(ks[0]),-2*np.sin(angle)*np.sin(3*ks[0])]
    bond=[-np.mean(p[:,None,None]*x/ep) for p in part]
    shift=-sum(b*(1-np.cos(r*q))/4 for b,r in zip(bond,(1,3)))
    return old+shift


def run():
    mat=json.loads((HERE.parent/"../archive_3387_3421/3417/results.json").read_text(encoding="utf-8"))[-1]["root"]
    build=runpy.run_path(str(HERE.parent/"3453/independent_check.py"))["build"]
    shape=(16,6,4)
    xyz,par,t=build(shape,mat["angle"])
    e0=np.mean(abs(np.linalg.eigvalsh(t)))
    j=.1
    q=2*np.pi/shape[0]
    amplitudes=[.02,.01,.005]
    ed=[]
    for amp in amplitudes:
        y=1+amp*np.cos(q*xyz[:,0])
        hs=matrices(t,y)
        sea=2*e0-sum(np.mean(abs(np.linalg.eigvalsh(h))) for h in hs)
        sv=np.sqrt(y).reshape(shape)
        spring=j*np.mean((sv-np.roll(sv,1,axis=0))**2)
        ed.append(4*(sea+spring)/amp**2)
    limit=finite_kernel(shape,mat["angle"],j)
    assert abs((4*ed[-1]-ed[-2])/3-limit)<2e-8
    records=[]
    for amp in (.2,.6):
        y=1+amp*par
        upper,lower=ports(1+amp),ports(1-amp)
        a,b=upper[:3]@lower[:3],upper[3]*lower[3]
        ha,hb=matrices(t,y)
        assert max(np.max(abs(ha-a*t)),np.max(abs(hb-b*t)))<3e-15
        assert b>a>0
        sea=e0*(2-a-b)
        spring=3*j*(math.sqrt(1+amp)-math.sqrt(1-amp))**2
        k=.4
        f=2*(math.cos(mat["angle"])*math.sin(k)-math.sin(mat["angle"])*math.sin(3*k))
        df=2*(math.cos(mat["angle"])*math.cos(k)-3*math.sin(mat["angle"])*math.cos(3*k))
        records.append(dict(amplitude=amp,scale_A=a,scale_B=b,
                            local_uniform_scale_contrasts=[p[:3]@p[:3]-p[3]**2 for p in (upper,lower)],
                            conditional_band_speeds=[a*df,b*df],particle_hole_frequency_contrast=2*f*(a-b),
                            sea_loading_work_per_site=sea,pump_loading_work_per_site=spring,
                            post_return_fermion_work=0.))
    return dict(shape=shape,gradient_test_amplitudes=amplitudes,kernel_direct_from_finite_momenta=limit,
                finite_displacement_kernels_from_full_seas=ed,gradient_ratio=limit/q**2,
                uniform_band_mean_absolute=e0,checkerboard=records)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for p,q in zip(a,b): compare(p,q)
    else: assert math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=run()
    path=HERE/"independent_results.json"
    if args.check:
        compare(output,json.loads(path.read_text(encoding="utf-8")))
        print("PASS 3462 independent")
    else:
        path.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")
