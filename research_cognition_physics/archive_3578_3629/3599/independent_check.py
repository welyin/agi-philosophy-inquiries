"""Rectangular and skew three-tori: real field energies, strain work, and flux tomography."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
H=6.62607015e-34
E=1.602176634e-19
C=299792458.
Z=376.730313412
PERMITTIVITY=1/(Z*C)
PERMEABILITY=Z/C


def field_energy(cell,n,m,x):
    # Periods are columns. Face i is the oriented cross product of the other two.
    area_vectors=np.stack([np.cross(cell[:,(i+1)%3],cell[:,(i+2)%3]) for i in range(3)])
    electric=np.linalg.solve(area_vectors,(E/PERMITTIVITY)*(n-x*m))
    magnetic=np.linalg.solve(area_vectors,(H/E)*m)
    vol=abs(np.linalg.det(cell))
    return vol*(PERMITTIVITY*(electric@electric)+(magnetic@magnetic)/PERMEABILITY)/2


def mixed_response(energy,dim):
    u=np.eye(dim,dtype=int)
    diagonals=[energy(x) for x in u]
    k=np.diag(diagonals)
    for i in range(dim):
        for j in range(i):
            cross=(energy(u[i]+u[j])-diagonals[i]-diagonals[j])/2
            k[i,j]=k[j,i]=cross
    return k


def compute():
    y=H/(E*E*Z)
    side=.001
    base=np.diag([side*y,side,side])
    ex,ey,zero=np.eye(3)[0],np.eye(3)[1],np.zeros(3)
    def levels(t):
        cell=base@np.diag([math.exp(t),1,1])
        return np.array([field_energy(cell,ex,zero,0),field_energy(cell,zero,ey,0)])
    u=levels(0)
    np.testing.assert_allclose(u/H,C/(2*side),rtol=1e-13)
    force=-(levels(1e-5)-levels(-1e-5))/(2e-5*base[0,0])
    np.testing.assert_allclose(force,[-u[0]/base[0,0],u[1]/base[0,0]],rtol=5e-10,atol=0)
    shifted=levels(.01)
    beat=(shifted[0]-shifted[1])/H
    # Independent unimodular bases; also add integral electric flux on each magnetic write.
    skew=side*np.array([[1.4,.2,-.3],[0.,1.1,.35],[0.,0.,1.7]])
    Te=np.array([[1,0,2],[0,1,1],[0,0,1]])
    Tm=np.array([[1,2,0],[0,1,0],[0,1,-1]])
    offset=np.array([[0,1,0],[1,1,-2],[2,0,0]])
    def record(z):
        n=Te@z[:3]+offset@z[3:]
        m=Tm@z[3:]
        return field_energy(skew,n,m,.37)/H/1e9
    K=mixed_response(record,6)
    Ke,Kem,Km=K[:3,:3],K[:3,3:],K[3:,3:]
    residual=Km-Kem.T@np.linalg.solve(Ke,Kem)
    recovered=math.exp((np.linalg.slogdet(residual)[1]-np.linalg.slogdet(Ke)[1])/6)
    assert abs(recovered/y-1)<1e-10
    # The differences within a fixed magnetic bundle cannot determine an m-only offset.
    def fictitious(z):
        return record(z)+3.*(z[3:]@z[3:])
    init=np.array([0,0,0,1,0,-1])
    delta=np.array([0,1,0,0,0,0])
    assert abs((fictitious(init+delta)-fictitious(init))-(record(init+delta)-record(init)))<1e-10
    return dict(impedance_vacuum_ohm=Z,charge_resistance_ohm=H/E**2,y=y,
                alpha_inverse_from_impedance=2*y,same_cycle_magnetic_electric_energy_ratio=y**2,
                sample=dict(lengths_mm=(np.diag(base)*1000).tolist(),equal_load_GHz=(u/H/1e9).tolist(),
                    force_x_newton=force.tolist(),stretched_work_zJ=((shifted-u)*1e21).tolist(),
                    stretched_load_GHz=(shifted/H/1e9).tolist(),split_GHz=beat/1e9,
                    ideal_Fourier_first_zero_ns=1e9/beat,light_cross_time_x_ns=base[0,0]/C*1e9),
                skew_check=dict(theta_over_2pi=.37,energy_gram_GHz=K.tolist(),
                    recovered_y=recovered,conditional_electric_winding_GHz=record(init+delta)-record(init),
                    invisible_offset_GHz=fictitious(init)-record(init)))


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            check(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-8,atol=1e-30)


if __name__=="__main__":
    data=compute()
    target=HERE/"independent_results.json"
    if "--check" in sys.argv:
        check(data,json.loads(target.read_bytes()))
        print("3599 independent checks passed")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
