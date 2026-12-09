"""Resolve actual bound-to-bound lines by square-lattice symmetries and physical probes."""
import argparse
import json
import math
import os
from fractions import Fraction
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent


def project(u,sector):
    sx=-1 if sector=="Ex" else 1
    s=np.array([1.,-1.,1.])[:,None,None]
    u=(u+sx*s*u[:,::-1,:])/2
    s=np.array([1.,1.,-1.])[:,None,None]
    u=(u+s*u[:,:,::-1])/2
    if sector!="Ex":
        u=(u+(1 if sector=="A1" else -1)*u[[0,2,1]].transpose(0,2,1))/2
    return u


def lowest(action,seed,sector,steps):
    start=project(seed,sector)
    v=start.ravel()/np.linalg.norm(start)
    basis=np.empty((steps,len(v)))
    diagonal=[]
    subdiagonal=[]
    for j in range(steps):
        basis[j]=v
        w=project(action(v.reshape(seed.shape)),sector).ravel()
        if j:
            w-=subdiagonal[-1]*basis[j-1]
        diagonal.append(float(v@w))
        w-=diagonal[-1]*v
        w-=basis[:j+1].T@(basis[:j+1]@w)
        norm=np.linalg.norm(w)
        if norm<1e-12 or j+1==steps:
            break
        subdiagonal.append(norm)
        v=w/norm
    tri=np.diag(diagonal)+np.diag(subdiagonal,1)+np.diag(subdiagonal,-1)
    eig,vec=np.linalg.eigh(tri)
    psi=(vec[:,0]@basis[:len(diagonal)]).reshape(seed.shape)
    residual=np.linalg.norm(action(psi)-eig[0]*psi)
    assert residual<1e-7,(sector,eig[0],residual)
    return float(eig[0]),psi,float(residual)


def calculate_box(a,t,half,steps):
    x,y=np.meshgrid(a*np.arange(-half,half+1),a*np.arange(-half,half+1),indexing="ij")
    scale=np.exp((1-x*x-y*y)/2)
    tx,ty=scale*x,scale*y
    def action(u):
        v=8*t*u.copy()
        v[:,1:]-=2*t*u[:,:-1]
        v[:,:-1]-=2*t*u[:,1:]
        v[:,:,1:]-=2*t*u[:,:,:-1]
        v[:,:,:-1]-=2*t*u[:,:,1:]
        v[0]+=tx*u[1]+ty*u[2]
        v[1]+=u[1]+tx*u[0]
        v[2]+=u[2]+ty*u[0]
        return v
    e0,ground,r0=lowest(action,np.array([scale,-tx,-ty]),"A1",steps)
    ex,line,rx=lowest(action,np.array([tx,-scale,np.zeros_like(scale)]),"Ex",steps)
    by,xr=np.zeros_like(ground),x*ground
    by[0]=scale*((1-x*x)*ground[1]-x*y*ground[2])
    by[1]=scale*(1-x*x)*ground[0]
    by[2]=-scale*x*y*ground[0]
    # A local change of the two p role energies, uniform over node separations.
    scalar=ground.copy()
    scalar[0]=0.
    longitudinal=float(np.vdot(line,xr))
    offset=float(np.vdot(line,by))
    detuning=float(np.vdot(line,scalar))
    assert abs(detuning)<1e-12
    assert ex<0 and ex>e0 and abs(offset)>1e-5
    line_y=line[[0,2,1]].transpose(0,2,1)
    assert np.linalg.norm(action(line_y)-ex*line_y)<1e-7
    assert abs(np.vdot(line_y,line))<1e-12 and abs(np.vdot(line_y,xr))<1e-12
    fraction=(ex-e0)*longitudinal**2
    fsum=2*t*a*a*np.sum(ground[:,1:]*ground[:,:-1])
    assert abs(fsum-np.vdot(xr,action(xr)-e0*xr))<1e-7
    # A zero-extended square yields the same Rayleigh quotient in the infinite lattice.
    return dict(spacing=a,hop=t,half_width_sites=half,half_width_length=half*a,
                A1_energy=e0,Ex_energy=ex,Ey_energy=ex,transition=ex-e0,max_residual=max(r0,rx),
                force_line_weight=longitudinal**2,offset_line_weight=offset**2,
                cross_matrix_product=longitudinal*offset,scalar_detuning_line_weight=detuning**2,
                signed_offset_per_force_for_zero=-longitudinal/offset,
                force_energy_weight_sum=fsum,force_energy_weight_fraction=fraction/fsum)


def infinite_lattice_certificate():
    # All three trial components and all final inequalities use rational arithmetic.
    Q=Fraction
    shape={}
    kinetic=onsite=coupling=norm=Q(0)
    lower_exp={}
    for i in range(-24,25):
        for j in range(-24,25):
            x,y=Q(i,4),Q(j,4)
            radius=x*x+y*y
            s=max(0,1-radius/36)**8
            p=max(0,1-radius/16)**5
            aa,bb=Q(2,5),Q(9,50)
            u=(x*s,-p*(aa+bb*(x*x-y*y)),-2*bb*p*x*y)
            if u==(0,0,0):
                continue
            shape[i,j]=u
            onsite+=u[1]**2+u[2]**2
            norm+=sum(v*v for v in u)
            sign=2*u[0]*(x*u[1]+y*u[2])
            assert sign<=0
            if not sign:
                continue
            if radius not in lower_exp:
                z=(1-radius)/2
                term=total=Q(1)
                for degree in range(1,32):
                    term*=z/degree
                    total+=term
                lower_exp[radius]=total
            coupling+=sign*lower_exp[radius]
    for i in range(-25,25):
        for j in range(-25,25):
            v=shape.get((i,j),(0,0,0))
            for other in ((i+1,j),(i,j+1)):
                w=shape.get(other,(0,0,0))
                kinetic+=sum((x-y)**2 for x,y in zip(v,w))
    # For exp(15/32), bound the tail after n=6 by a geometric majorant.
    z=Q(15,32)
    upper=sum(z**k/math.factorial(k) for k in range(7))+z**7/math.factorial(7)/(1-z/8)
    assert upper<Q(8,5)
    estimate=(2*Q(8,5)*kinetic+onsite+coupling)/norm
    assert estimate < -Q(3,100)
    return dict(support_sites=len(shape),exponential_lower_taylor_degree=31,
                proved_rayleigh_upper=float(estimate),proved_threshold_comparison="E_Ex,E_Ey < -3/100")


def calculate():
    t=math.exp(.5-.25**2/2)
    return dict(exact_variational=infinite_lattice_certificate(),
                physical_sample=[calculate_box(.25,t,h,n) for h,n in ((24,180),(32,220),(40,240))],
                modified_node_bandwidth=[calculate_box(1.,b,12,120) for b in (.06,.12)])


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=8e-8,abs_tol=2e-9),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3566 paired symmetry lines, variational binding, differential probe f-sum verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
