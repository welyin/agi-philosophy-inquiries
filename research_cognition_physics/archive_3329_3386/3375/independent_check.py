"""Finite planar motion in the vector dipole force and a pair of angular spectroscopic rulers."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss

HERE=Path(__file__).resolve().parent
H=6.62607015e-34
MU=86.9091805*1.66053906660e-27/2
C=H*1.649e9*1e-18
R=12.65e-6
W=2*math.pi*22.8e3
HOLD=10e-6
AFTER=math.pi/(2*W)-HOLD/2
NOM=np.array([R,0.])
FIELD=np.array([1/math.sqrt(3),-math.sqrt(2/3)])
AXES=np.array([[1.,1.],[1.,-1.]])/math.sqrt(2)
WIDTH=.15e-6*math.sqrt(2)


def force(x,axis):
    radius=np.sqrt(np.sum(x*x,axis=1))
    r=x/radius[:,None]
    c=r@axis
    return C*((15*c*c-3)[:,None]*r-6*c[:,None]*axis)/radius[:,None]**4


def frequency(x,axis):
    r=np.sqrt(np.sum(x*x,axis=1))
    return -C/H*(3*((x@axis)/r)**2-1)/r**3


def distribution(nodes):
    if nodes==1:
        return np.ones(1),NOM[None,:].copy(),np.zeros((1,2))
    z,w=hermgauss(nodes)
    pts=np.stack(np.meshgrid(z,z,z,z,indexing="ij"),axis=-1).reshape(-1,4)*math.sqrt(2)
    weights=np.prod(np.stack(np.meshgrid(w,w,w,w,indexing="ij")),axis=0).ravel()/math.pi**2
    return weights,NOM+WIDTH*pts[:,:2],W*WIDTH*pts[:,2:]


def motion(nodes,sign,steps):
    p,x,v=distribution(nodes)
    def accel(y):
        return -W**2*(y-NOM)+sign*force(y,FIELD)/MU
    dt=HOLD/steps
    a=accel(x)
    for _ in range(steps):
        x=x+dt*v+.5*dt*dt*a
        next_a=accel(x)
        v=v+.5*dt*(a+next_a)
        a=next_a
    x=NOM+np.cos(W*AFTER)*(x-NOM)+np.sin(W*AFTER)*v/W
    y=x[:,1]*1e6
    d=np.sqrt(np.sum(x*x,axis=1))
    shifts=np.column_stack([frequency(x,axis) for axis in AXES])
    # An ideal narrow probe of the symmetric branch; subtract each isolated-atom transition.
    return dict(x_minus_d0_um=float(p@(x[:,0]-R)*1e6),y_um=float(p@y),
                y_second_um2=float(p@(y*y)),distance_minus_d0_um=float(p@(d-R)*1e6),
                probe_odd_kHz=float(p@(shifts[:,0]-shifts[:,1])/2000),
                mean_probe_shifts_kHz=(p@shifts/1000).tolist())


def compute():
    mag=2*math.sqrt(2)*C/R**4
    f=force(NOM[None,:],FIELD)[0]
    assert abs(f[0]/mag)<1e-14 and abs(f[1]/mag-1)<1e-14
    row={}
    for nodes,steps in [(1,800),(5,400),(7,800)]:
        row[str(nodes)]={str(sign):motion(nodes,sign,steps) for sign in [-1,0,1]}
    thermal=row["7"]
    yp,ym=[thermal[k]["y_um"] for k in ["1","-1"]]
    mean=(yp+ym)/2
    variance=(thermal["1"]["y_second_um2"]+thermal["-1"]["y_second_um2"])/2-mean**2
    nullvar=thermal["0"]["y_second_um2"]-thermal["0"]["y_um"]**2
    error={key:max(abs(row["5"][str(s)][key]-thermal[str(s)][key]) for s in [-1,0,1])
           for key in ["y_um","probe_odd_kHz","y_second_um2"]}
    assert error["probe_odd_kHz"]<.001
    angles=np.deg2rad([0.,30.,np.rad2deg(math.acos(1/math.sqrt(3))),70.,90.])
    design=[]
    for t in angles:
        for a in [3*(3*np.cos(t)**2-1),6*np.sin(t)*np.cos(t)]:
            design.append([-a,a])
    maximum_y=2*mag/(MU*W**2)*math.sin(W*HOLD/2)
    return dict(inputs=dict(distance_um=R*1e6,C3_over_h_GHz_um3=1.649,
                            frequency_kHz=22.8,assumed_single_atom_rms_um=.15,
                            hold_us=HOLD*1e6,after_us=AFTER*1e6),
                angular_design_singular_values=np.linalg.svd(design,compute_uv=False).tolist(),
                magic_force_on_atom_N=mag,magic_radial_force_N=f[0],
                maximum_y_linear_um=maximum_y*1e6,
                local_excitation_unresolved_exchange_branch=dict(mean_y_um=mean,
                    variance_y_um2=variance,baseline_variance_um2=nullvar,
                    excess_variance_um2=variance-nullvar,spin_position_mean_um=(yp-ym)/2),
                drift_convergence=error,runs=row)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for p,q in zip(a,b):compare(p,q)
    else:
        assert math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-9),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=compute()
    dest=HERE/"independent_results.json"
    if args.check:
        compare(out,json.loads(dest.read_text(encoding="utf-8")))
        print("3375 angular degeneracy, transverse force, conditional widths and two rulers passed")
    else:
        dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
