"""Exact certificate for the largest per-ring electromagnetic compensation."""
import argparse
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial


ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT/"inputs.json").read_text("utf8"))
TARGET = F(*P["target_squared"])


def symmetry_check():
    bits = [s for s in range(16) if s.bit_count()==2]
    sites = list(itertools.product(bits,repeat=2))
    index = {s:i for i,s in enumerate(sites)}
    forward = np.zeros((36,36),int)
    double = np.array([(up&down).bit_count() for up,down in sites])
    coord = (-1,1,1,-1)
    dip2 = np.array([sum(coord[i]*((a>>i&1)+(b>>i&1)) for i in range(4)) for a,b in sites])
    assert np.all(dip2%2==0)
    dip = dip2//2
    for c,site in enumerate(sites):
        for spin,state in enumerate(site):
            for i in range(4):
                j = (i+1)%4
                if state>>i&1 and not state>>j&1:
                    dest = list(site)
                    dest[spin] ^= (1<<i)|(1<<j)
                    # Both the fermion winding and the pi edge give -1 at the seam.
                    forward[index[tuple(dest)],c] = -1
    hop = forward+forward.T
    def transform(mask, offset, orient):
        return sum((mask>>i&1)<<((offset+orient*i)%4) for i in range(4))
    groups = set()
    for site in sites:
        orbit = {tuple(transform(mask,k,s)^hole for mask in site[::direction])
                 for k,s,hole,direction in itertools.product(range(4),(-1,1),(0,15),(-1,1))}
        groups.add(tuple(sorted(orbit)))
    groups = sorted(groups,key=lambda g:(double[index[g[0]]],g[0]))
    basis = np.array([[s in g for g in groups] for s in sites],int)
    star = np.array([[0,0,-4,0,0,0],[0,0,-8,0,0,0],[-1,-1,0,-2,-1,-1],
                     [0,0,-4,0,0,0],[0,0,-4,0,0,0],[0,0,-8,0,0,0]])
    def exact(a,b):
        assert np.array_equal(a,b)
    exact(hop@basis,basis@star)
    exact(double[:,None]*basis,basis*np.array([0,0,1,1,2,2]))
    exact(basis.T@basis,np.diag([4,2,16,8,4,2]))
    src_j = (forward-forward.T)@basis
    j = src_j[:,:1]
    exact(src_j,j@np.array([[1,1,0,-2,1,-1]]))
    exact(j.T@j,[[16]])
    exact(hop@j,np.zeros_like(j))
    exact(double[:,None]*j,j)
    src_d = dip[:,None]*basis
    electric = np.stack([src_d[:,2],src_d[:,3],src_d[:,4]//2],axis=1)
    exact(src_d,electric@np.array([[0,0,1,0,0,0],[0,0,0,1,0,0],[0,0,0,0,2,0]]))
    exact(electric.T@electric,np.diag([8,8,2]))
    exact(hop@electric,electric@np.array([[0,-2,-1],[-2,0,0],[-4,0,0]]))
    exact(double[:,None]*electric,electric*np.array([1,1,2]))
    return hop, forward, dip, double


def response(x):
    w = 8*(4-x*x)/(1-x*x)
    b = math.sqrt(w)
    p,n = 1/(1-x),1/(1+x)
    norm = 16+(192*(p*p+n*n)+128)/w
    k = 2/(b*norm)*32*(2+x)/((1+x)*(2-x))
    alpha = 2/(b*norm)*(8*(w+8+8*n*n)**2/(w*(w-4-4*n))+128*(1+n**3)/w)
    dou = (16+(128+384*n*n)/w)/norm
    return dict(U=x*b, E0=-b*(1-x), K=k, alpha=alpha, C=k-2*float(TARGET)*alpha,
                total_double_occupancy=dou, uniform_current_line_gap=b)


def coefficients():
    # P/Q = b C, b² = W/D. Object arrays keep *integer* polynomial arithmetic.
    x = Polynomial(np.array([0,1],dtype=object))
    d = 1-x*x
    w = 8*(4-x*x)
    n = 1+x
    a = w*n*n+8*d*n*n+8*d
    b = w*n-4*d*n-4*d
    v = n**3*w*b
    e = 8*a*a+128*(n**3+1)*d*b
    kn,kd = 32*(2+x),n*(2-x)
    p = 2*d*(4-x*x)*(5*kn*v-14*e*kd)
    q = 32*(4-2*x*x+x**4)*5*v*kd
    def derivative(poly):
        return Polynomial(np.array([i*c for i,c in enumerate(poly.coef) if i],dtype=object))
    s = 2*(derivative(p)*q-p*derivative(q))*w*d-p*q*(derivative(w)*d-w*derivative(d))
    return tuple([int(a) for a in item.coef] for item in (p,q,w,d,s))


def evaluate(poly,x):
    z = F(0)
    for c in reversed(poly):
        z = z*x+c
    return z


def interval(poly,lo,hi):
    """Enclose a polynomial by rational Horner arithmetic for x in [lo,hi]."""
    lower = upper = F(0)
    for c in reversed(poly):
        products = (lo*lower,hi*lower,lo*upper,hi*upper)
        lower,upper = min(products)+c,max(products)+c
    return lower,upper


def certificate():
    p,q,w,d,s = coefficients()
    degree = len(s)-1
    # x=y/(1+y) maps 0<x<1 onto positive y.
    shifted = [sum(s[i]*math.comb(degree-i,j-i) for i in range(j+1)) for j in range(degree+1)]
    signs = [1 if c>0 else -1 if c<0 else 0 for c in shifted]
    nonzero = [c for c in signs if c]
    changes = sum(a!=b for a,b in zip(nonzero,nonzero[1:]))
    assert changes==1 and nonzero[0]>0>nonzero[-1]
    lo,hi = F(0),F(1)
    for _ in range(48):
        mid = (lo+hi)/2
        if evaluate(s,mid)>0:
            lo=mid
        else:
            hi=mid
    pl,pu=interval(p,lo,hi)
    ql,qu=interval(q,lo,hi)
    wl,wu=interval(w,lo,hi)
    dl,du=interval(d,lo,hi)
    assert min(pl,ql,wl,dl)>0
    lower,upper=pl**2*dl/(qu**2*wu),pu**2*du/(ql**2*wl)
    assert F(*P["certified_lower_rational"])**2<lower<=upper<F(*P["certified_upper_rational"])**2
    for x in (F(0),F(2,5),F(4,5),F(9,10)):
        a = float(evaluate(p,x)/evaluate(q,x))/math.sqrt(evaluate(w,x)/evaluate(d,x))
        assert abs(response(float(x))["C"]-a)<1e-14
    return dict(stationary_degree=degree, transformed_coefficient_signs=signs, sign_variations=changes,
                rigor_x_interval=[str(lo),str(hi)],
                certified_C_interval=[float(F(*P[key])) for key in ("certified_lower_rational",
                                                                    "certified_upper_rational")],
                optimizer=response(float((lo+hi)/2)))


def run():
    hop,forward,dip,double=symmetry_check()
    cert=certificate()
    samples=[]
    for u in P["energy_window_U"]:
        eig,vec=np.linalg.eigh(hop+np.diag(u*double))
        gaps=eig[1:]-eig[0]
        g=vec[:,0]
        jg=(forward-forward.T)@g/4
        k= -g@(hop@g)/16 -2*np.sum(abs(vec[:,1:].T@jg)**2/gaps)
        a=2*np.sum(abs(vec[:,1:].T@(dip*g))**2/gaps)
        formula=response(u/(u-eig[0]))
        err=max(abs(k-formula["K"]),abs(a-formula["alpha"]),abs(eig[0]-formula["E0"]),
                abs((g*g)@double-formula["total_double_occupancy"]))
        assert err<1e-11
        samples.append(dict(U=u,E0=eig[0],K_measured=k,alpha_measured=a,largest_error=err))
    host=json.loads((ROOT/P["host_results"]).read_text("utf8"))
    e,m,_=host["coexisting_three_e_M_ratio"]
    deficit=float(TARGET)*e-m
    high=float(F(*P["certified_upper_rational"]))
    tol=P["host_coefficient_test_halfwidth"]
    dmin=deficit-(1+float(TARGET))*tol
    dmax=deficit+(1+float(TARGET))*tol
    lower=float(F(*P["certified_lower_rational"]))
    n_axis=math.ceil(dmin/high)
    n_any=math.ceil(3*dmin/high)
    assert n_axis==18 and 18*lower>dmax and n_any==52 and 52*lower>3*dmax
    budgets={}
    for label,orb,occ in (("disconnected",P["named_inert_orbitals"],P["named_inert_particles"]),
                          ("all_slots",P["all_host_orbitals"],P["all_host_particles"])):
        rings=min(orb//8,occ//4)
        budgets[label]=dict(rings=rings,largest_average_compensation=rings*high/3,
                            remaining_mean_deficit=dmin-rings*high/3)
    return dict(certificate=cert,full_36_state_spectral_checks=samples,host_deficit=deficit,
                host_test_deficit_range=[dmin,dmax],minimum_per_coordinate_normal=n_axis,
                necessary_minimum_for_any_orientations=n_any,inventory=budgets,
                equal_axis_orbitals=3*n_axis*8,equal_axis_particles=3*n_axis*4)


def close(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,str):return a==b
    return math.isclose(a,b,abs_tol=3e-10,rel_tol=3e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    path=ROOT/"results.json"
    if args.check:
        assert close(result,json.loads(path.read_text("utf8"))), "3507 mismatch"
        print("3507 all-U algebraic certificate and inventory check passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
