"""Massive complex Gaussian nearest-neighbor carrier and its background link determinant."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
K=P["kappa"]


def momentum(n):
    # Midpoint quadrature; these are independent approximations to infinite-volume integrals.
    p=(np.arange(n)+.5)*2*math.pi/n
    u=np.ix_(p,p,p,p)
    prop=1/(1-2*K*sum(np.cos(x) for x in u))
    beta=8*K**4*np.mean((np.sin(u[0])*np.sin(u[1]))**2*prop**4)
    contact=2*K*np.mean(np.cos(u[1])*prop)
    def transverse(q):
        den=[1-2*K*sum(np.cos(x+sign*d/2) for x,d in zip(u,q)) for sign in [-1,1]]
        return contact-4*K*K*np.mean(np.sin(u[1])**2/(den[0]*den[1]))
    zero=transverse(np.zeros(4))
    vals=[]
    for val in P["heldout_axis_q"]:
        # Equal lattice squared momentum for an axial and a diagonal drive.
        s=2*math.asin(math.sin(val/2)/math.sqrt(2))
        h2=4*math.sin(val/2)**2
        vals.append({"q":val,"diagonal_component":s,"qhat2":h2,
                     "beta_axis":(transverse([val,0,0,0])-zero)/h2,
                     "beta_bisector":(transverse([s,0,s,0])-zero)/h2})
    return {"grid":n,"beta_IR":beta,"contact_residual_q0":zero,"heldout":vals}


def integer_moments(max_power=216):
    """Exact integer Fourier moments, separate from quadrature and gauge probes."""
    rmax=max_power//2
    normal=[math.comb(2*r,r) for r in range(rmax+1)]
    sine=[v//(r+1) for r,v in enumerate(normal)]  # moments with 2 sin^2
    coeff=[1]+[0]*rmax
    for axis in [sine,sine,normal,normal]:
        coeff=[sum(math.comb(2*r,2*j)*coeff[j]*axis[r-j] for j in range(r+1))
               for r in range(rmax+1)]
    terms=[2*K**4*math.comb(2*r+3,3)*K**(2*r)*v for r,v in enumerate(coeff)]
    n=max_power+1
    x=8*K
    tail=8*K**4*math.comb(n+3,3)*x**n/(1-x*(n+4)/(n+1))
    return {"degree":max_power,"partial_sum":math.fsum(terms),"analytic_positive_tail_bound":tail,
            "first_three_nonzero_terms":terms[:3]}


def finite_links():
    n=P["local_torus_L"]
    shape=(n,)*4
    torus=np.indices(shape).reshape(4,-1).T
    k=2*math.pi*torus/n
    prop=1/(1-2*K*np.cos(k).sum(axis=1))
    ends=np.array([[0,0,0,0],[1,0,0,0],[0,1,0,0],[1,1,0,0]])
    amp=np.exp(1j*k@ends.T)
    green=(amp.conj().T@(prop[:,None]*amp)/len(k)).real
    g0,g1=green[0,:2]
    assert abs(g0-8*K*g1-1)<1e-13
    first=2*(K*g1-K*K*(g0*g0-g1*g1))
    nodes=np.ravel_multi_index(ends.T,shape)
    h=np.eye(n**4,dtype=complex)
    source=np.arange(n**4)
    for j,step in enumerate(np.eye(4,dtype=int)):
        dest=np.ravel_multi_index(((torus+step)%n).T,shape)
        h[source,dest]-=K
        h[dest,source]-=K
    bare=np.linalg.slogdet(h)[1]
    a,b=P["link_angles_rad"]
    values=[]
    for x,y in [(a,0),(0,b),(a,b),(a,-b)]:
        du=np.zeros((4,4),complex)
        for i,angle in [(0,x),(2,y)]:
            du[i,i+1]=-K*(np.exp(1j*angle)-1)
            du[i+1,i]=du[i,i+1].conjugate()
        val=np.linalg.slogdet(np.eye(4)+green@du)[1]
        # Independent full finite matrix with every compact link represented.
        changed=h.copy()
        changed[np.ix_(nodes,nodes)]+=du
        direct=np.linalg.slogdet(changed)[1]-bare
        assert abs(direct-val)<2e-12
        if x*y==0:assert abs(val-math.log1p(first*(1-math.cos(x+y))))<2e-13
        values.append(val)
    return {"L":n,"g0":g0,"g1":g1,"single_link_angular_coefficient":first,
            "single_costs":values[:2],"same_opposite_costs":values[2:],
            "same_minus_opposite":values[2]-values[3],
            "same_sign_connected_cost":values[2]-sum(values[:2]),
            "opposite_sign_connected_cost":values[3]-sum(values[:2]),
            "plaquette_only_same_minus_opposite":-4*K**4*math.sin(a)*math.sin(b)}


def run():
    mass=math.acosh(1/(2*K)-3)
    beta=[momentum(n) for n in P["brillouin_grids"]]
    moments=integer_moments()
    assert abs(beta[-1]["beta_IR"]-moments["partial_sum"])<1e-15
    assert abs(beta[0]["beta_IR"]-beta[1]["beta_IR"])<1e-9
    assert beta[-1]["beta_IR"]>2*K**4 and abs(beta[-1]["contact_residual_q0"])<1e-13
    return {"mass_inverse_time":mass,"flat_axis_correlation_length":1/mass,
            "scalar_energy_at_heldout_p":math.acosh(math.cosh(mass)+sum(1-math.cos(p) for p in P["scalar_test_p"])),
            "small_p_scalar_E2_slope":mass/math.sinh(mass),"primitive_plaquette_beta":2*K**4,
            "bulk":beta,"positive_moments":moments,"gauge_port":finite_links()}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    else: assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-12),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    result=run()
    dest=HERE/"results.json"
    if opts.check:
        compare(result,json.loads(dest.read_text(encoding="utf8")))
        print("3387 complex scalar determinant, all-axis kernel, compact finite-angle holdout verified")
    else:
        dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
