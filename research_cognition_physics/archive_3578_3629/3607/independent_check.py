"""Translated thin shell potentials vs direct Newton-kernel surface-current quadrature."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
G=6.67430e-11
C=299792458.
L=.08
RADII=(.2,.4)
D=.035
FACTOR=2*G*L/C**2


def kernel(rho,z,xring,xsource,zsource,r,order):
    phi=2*np.pi*np.arange(order)/order
    offset=xsource-xring
    rr=np.sqrt(rho*rho+offset**2-2*rho*offset*np.cos(phi)+(z-zsource)**2)
    return np.mean((1-offset*np.cos(phi)/rho)/np.maximum(r,rr)**3)


def direct(rho,z,xring,xsource,zsource,r,order=40):
    mu,weight=np.polynomial.legendre.leggauss(order)
    az=2*np.pi*np.arange(2*order)/(2*order)
    nx=np.sqrt(1-mu**2)[:,None]*np.cos(az)
    ny=np.sqrt(1-mu**2)[:,None]*np.sin(az)
    total=0.
    for phi in 2*np.pi*np.arange(order)/order:
        cs,sn=np.cos(phi),np.sin(phi)
        dx=xring+rho*cs-xsource-r*nx
        dy=rho*sn-r*ny
        dist=np.sqrt(dx**2+dy**2+(z-zsource-r*mu[:,None])**2)
        total+=np.dot(weight,np.mean((nx*cs+ny*sn)/dist,axis=1))/2
    return 3*total/(order*r*rho)


def pair(rho,z,xring,dx,dz,imbalance=0.):
    a=kernel(rho,z,xring,dx,dz,RADII[0],160)
    b=kernel(rho,z,xring,-dx,-dz,RADII[1],160)
    value=(1+imbalance)*a-(1-imbalance)*b
    return value


def sample(rho,z,xring,dx,dz,imbalance=0.):
    scaled=pair(rho,z,xring,dx,dz,imbalance)
    omega=FACTOR*scaled
    return dict(rho=rho,z=z,ring_center_x=xring,half_dx=dx,half_dz=dz,
                angular_imbalance=imbalance,omega=omega,
                spin_odd_loop_time=-4*np.pi*rho**2*omega/C**2)


def compute():
    axial=[]
    for rho in [.12,.30,.6,.9]:
        for z in [0.,.4*rho,-.4*rho]:
            axial.append(sample(rho,z,0.,0.,D))
    lateral=[sample(.6,.24,x,D,0.) for x in [0.,.12,-.12]]
    offaxis=[]
    for rho in [.6,.9]:
        for dz in [D,-D]:
            offaxis.append(sample(rho,.4*rho,.12,D,dz,.05))
    error=0.
    for rho,z,xr,dx,dz in [(.6,.24,.12,D,D),(.9,-.36,0.,0.,D),(.12,0.,0.,0.,D)]:
        for sign,r in zip([1,-1],RADII):
            solar=kernel(rho,z,xr,sign*dx,sign*dz,r,160)
            mass=direct(rho,z,xr,sign*dx,sign*dz,r)
            error=max(error,abs(solar-mass)/abs(solar))
    assert error<2e-10
    # A concentric residual that matches only the upper external pickup at .6.
    rho=.6
    z=.4*rho
    flat=(rho**2+z**2)**-1.5
    fit=pair(rho,z,0.,0.,D)/(2*flat)
    mimics=[sample(radius,np.sign(sign)*.4*radius,0.,0.,0.,fit)
            for radius in [.6,.9] for sign in [1,-1]]
    for rho in [.6,.9]:
        hi=pair(rho,.4*rho,0.,0.,D)
        lo=pair(rho,-.4*rho,0.,0.,D)
        assert abs(hi+lo)<2e-14 and abs(pair(rho,0.,0.,0.,D))<1e-14
    assert abs(lateral[0]["omega"])/FACTOR<1e-13
    assert abs(lateral[1]["omega"]+lateral[2]["omega"])/FACTOR<1e-13
    return dict(constants=dict(G=G,c=C,L=L,radii=RADII,half_offset=D),balanced_axial=axial,
                balanced_lateral=lateral,combined=offaxis,single_detector_concentric_fit=fit,
                concentric_holdouts=mimics,max_direct_single_shell_relative_difference=error)


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return [clean(v) for v in x]
    return float("%.12g"%x)


def same(a,b,k=""):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[key],b[key],key) for key in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y,k) for x,y in zip(a,b))
    tol={"omega":1e-41,"spin_odd_loop_time":1e-57,
         "max_direct_single_shell_relative_difference":1e-12}.get(k,1e-16)
    return abs(a-b)<tol+1e-10*abs(a)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=clean(compute())
    path=HERE/"independent_results.json"
    if args.check:
        assert same(data,json.loads(path.read_text(encoding="utf-8")))
        print("3607 independent check passed")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
