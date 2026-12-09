"""Single sphere hard process, normalized current residues and two soft readouts."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def generators(n):
    basis=[]
    for a in range(n):
        for b in range(a+1,n):
            x=np.zeros((n,n),complex)
            x[a,b]=x[b,a]=0.5
            y=np.zeros_like(x)
            y[a,b],y[b,a]=-0.5j,0.5j
            basis.extend((x,y))
    for j in range(1,n):
        diagonal=[1]*j+[-j]+[0]*(n-j-1)
        basis.append(np.diag(diagonal)/math.sqrt(2*j*(j+1)))
    return basis


def adjoint_sum(n,k):
    ts=np.array(generators(n))
    comm=np.array([[a@b-b@a for b in ts] for a in ts])
    adj=2*np.einsum("aij,bcji->bac",ts,comm)
    res=(2/k)*np.sum(adj.conj().transpose(0,2,1)@adj,axis=0)
    np.testing.assert_allclose(res,2*n/k*np.eye(n*n-1),atol=1e-12)
    return float(res[0,0].real)


def hard_shape(x,y,z):
    assert abs(x+y+z)<1e-12 and 0<x<1 and -1<y<0 and -1<z<0
    gamma=math.exp(sum(math.lgamma(1-a)-math.lgamma(1+a) for a in (x,y,z)))
    result=x*y*gamma/(z*(1+z))
    # Alternative sphere integral at z-coordinate of vertex 2. Absolute value
    # via analytic continuation; the two gamma poles here have negative arguments.
    log_beta=(math.lgamma(1-x)+math.lgamma(1-y)+math.lgamma(x+y-1)
              -math.lgamma(x)-math.lgamma(y)-math.lgamma(2-x-y))
    np.testing.assert_allclose(result,(1+z)*math.exp(log_beta),rtol=1e-10)
    return result


def experiment(alpha,mass,p,angle,c2):
    theta=math.radians(angle)
    energy=math.hypot(p,mass)
    xaxis=np.array([1.,0,0])
    out=np.array([math.cos(theta),math.sin(theta),0.])
    legs=np.array([p*xaxis,-p*xaxis,p*out,-p*out])
    signs=np.array([-1.,-1.,1.,1.])
    charged=np.array([1.,0.,1.,0.])
    momenta=np.column_stack((np.full(4,energy),legs))
    # omega=1 in the soft coefficients. The physical frequency is restored
    # through the common 1/omega in both amplitudes.
    vector=((signs*charged/energy)@momenta)
    tensor=math.sqrt(alpha/2)*np.einsum("i,ij,ik->jk",signs/energy,momenta,momenta)
    q_lower=np.array([-1.,0,0,1.])
    np.testing.assert_allclose(q_lower@tensor,0.,atol=1e-12)
    np.testing.assert_allclose(q_lower@vector,0.,atol=1e-12)
    h=(tensor[1,2]+tensor[2,1])/math.sqrt(2)
    intensity=c2*vector[2]**2
    ratio=h*h/intensity
    closed=4*alpha*p*p*math.cos(theta)**2/c2
    np.testing.assert_allclose(ratio,closed)
    x=alpha*p*p
    z=-x*(1-math.cos(theta))/2
    y=-x-z
    return {"degrees":angle,"hard_shape":round(hard_shape(x,y,z),10),
            "soft_selected_gauge_weight":round(float(intensity),10),
            "soft_cross_tensor_weight":round(float(h*h),10),
            "tensor_to_gauge_intensity":round(float(ratio),10)}


def run(c):
    source=json.loads((HERE/c["source"]).read_bytes())
    t=source["left_fifth_coupling"]
    survivors=[(i,j) for i in range(4) for j in range(i,4) if sum(t[i:j+1])%1==0]
    assert set(survivors)=={(0,0),(1,1),(0,1),(3,3)}
    alpha=4/c["slope_pole_in_mass_squared"]
    mass=abs(c["kk_number"])/c["spectator_circle_radius"]
    rows={}
    for n in c["tested_groups"]:
        c2=adjoint_sum(n,c["adjoint_current_level"])
        rows[str(n)]=[experiment(alpha,mass,c["cm_momentum"],angle,c2) for angle in c["angles_deg"]]
    return {"independent_slope":alpha,"external_4d_masses":[mass,mass],"channels":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        assert json.loads((HERE/"results.json").read_bytes())==result
        print("3154 normalized soft emissions, hard sphere amplitude and Ward checks OK")
    else:
        print(json.dumps(result,indent=2))
