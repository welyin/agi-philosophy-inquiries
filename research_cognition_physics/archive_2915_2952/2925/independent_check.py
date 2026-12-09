"""Nuclear radial integrals, rotor projections, and a positive moment-preserving family."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
Z=70
K0=(2.3327,.1444)
K1=(2.34,.136)
R0=6.7733
DR=.0133


def gauss(n,a,b):
    x,w=np.polynomial.legendre.leggauss(n)
    return (b+a+(b-a)*x)/2,(b-a)*w/2


# Intrinsic ellipsoidal volume in unit-ball radius and cos(theta).
U,WU=gauss(48,0,1)
ZETA,WZ=gauss(32,-1,1)
VOLUME=1.5*(WU*U**2)[:,None]*WZ[None,:]


def axes(s,qb):
    q=100*qb/Z
    return math.sqrt((5*s-2.5*q)/3),math.sqrt((5*s+5*q)/3)


def coordinates(s,qb):
    a,c=axes(s,qb)
    z=U[:,None]*c*ZETA[None,:]
    r=U[:,None]*np.sqrt(a*a*(1-ZETA**2)+c*c*ZETA**2)[None,:]
    return r,z


def kernel(r,k):
    p,alpha=k
    return r**p*np.exp(-alpha*r)


def mu(s,q,k):
    r,_=coordinates(s,q)
    return float(np.sum(VOLUME*kernel(r,k)))


def ball(R,k):
    return float(3*np.dot(WU*U**2,kernel(R*U,k)))


def find(f,target,lo,hi):
    assert f(lo)<target<f(hi)
    for _ in range(60):
        mid=(hi+lo)/2
        if f(mid)<target:
            lo=mid
        else:
            hi=mid
    return (hi+lo)/2


def moments(s,q):
    r,z=coordinates(s,q)
    r2=r*r
    q2=3*z*z-r2
    leg4=(35*z**4-30*z*z*r2+3*r2*r2)/8
    return dict(s=float(np.sum(VOLUME*r2)),q=float(np.sum(VOLUME*q2)),r4=float(np.sum(VOLUME*r2*r2)),
                M2_eb=Z/100*math.sqrt(5/(16*math.pi))*float(np.sum(VOLUME*q2)),
                M4_eb2=Z/1e4*math.sqrt(9/(4*math.pi))*float(np.sum(VOLUME*leg4)))


def solve(r0=R0,dr=DR,q0=7.82,q1=7.59):
    s0=find(lambda s:mu(s,q0,K0),ball(r0,K0),12.,40.)
    converted=find(lambda r:ball(r,K1),mu(s0,q0,K1),5.,8.)
    s1=find(lambda s:mu(s,q1,K1),ball(converted+dr,K1),12.,40.)
    m0,m1=moments(s0,q0),moments(s1,q1)
    for s,q,row in ((s0,q0,m0),(s1,q1,m1)):
        np.testing.assert_allclose([row["s"],row["q"],row["r4"],row["M4_eb2"]],
                                   [s,100*q/Z,(25*s*s+5*(100*q/Z)**2)/21,
                                    45*q*q/(56*math.sqrt(math.pi)*Z)],rtol=1e-12)
    return dict(at_174=m0,at_176=m1,converted_174=converted,r4_gain=m1["r4"]-m0["r4"])


def perturb(s,q):
    # Exact function h=u^4 minus its orthogonal projection onto the three fixed kernels.
    # The continuous integrals are approximated twice, at two independent quadrature orders.
    a,c=axes(s,q)
    k,b=K1
    limits=[]
    for n in (64,96):
        u,w=gauss(n,0,1)
        g=w*u*u
        base=np.column_stack((np.ones(n),u*u,u**k*np.exp(-b*a*u)))
        coeff=np.linalg.solve((base*g[:,None]).T@base,(base*g[:,None]).T@(u**4))
        h=u**4-base@coeff
        dense=np.linspace(0,1,8193)
        vals=dense**4-coeff[0]-coeff[1]*dense**2-coeff[2]*dense**k*np.exp(-b*a*dense)
        # Lipschitz certifies also the intervals between mesh points.
        ceiling=float(max(abs(vals))+(4+2*abs(coeff[1])+abs(coeff[2])*(k+b*a))/(2*8192))
        residual=(base*g[:,None]).T@(h/ceiling)
        assert max(abs(residual))<1e-12
        projection_test=float(np.dot(g*h,u**4))
        assert projection_test>0 and abs(projection_test-float(np.dot(g,h*h)))<1e-12
        delta=.8*3*a**2/c*a**3*projection_test/ceiling
        limits.append(delta)
    assert abs(limits[0]-limits[1])<1e-9
    return dict(positive_density_min_over_base=.2,
                inscribed_ball_radius=a,baseline_scalar_r4=moments(s,q)["r4"],
                scalar_r4_change_for_each_sign=limits[-1],
                separation_for_two_positive_profiles=2*limits[-1],
                integrable_dimensionless_perturbation_projection=coeff.tolist(),
                simultaneous_kernel=[k,b],max_abs_h_bound=ceiling)


def rotor():
    x={}
    for isotope,q,m2,s2,m4,lower,upper in (
        (172,7.91,2.456,.012,.22,.18,.12),
        (174,7.82,2.439,.012,.21,.18,.14),
        (176,7.59,2.325,.018,.28,.20,.11)):
        def project(qb):
            return 45*qb**2/(56*math.sqrt(math.pi)*Z)
        # Model s arbitrary: the rank-four orientation projection eliminates s.
        m=moments(28.25,q)
        x[str(isotope)]=dict(q_mu=q,q_rotor_from_e2=m2*math.sqrt(16*math.pi/5),
            q_rotor_error_from_e2=s2*math.sqrt(16*math.pi/5),E2_calculated=m["M2_eb"],E2_read=m2,
            E4_calculated=m["M4_eb2"],E4_reported_positive=m4,E4_range=[m4-lower,m4+upper],
            E4_predicted_box_if_q_within_0p3=[project(q-.3),project(q+.3)])
    return x


def get():
    m=solve()
    # Isotope-specific or coherent variations of quoted radii and quadrupoles.
    extremal=[solve(R0+e*.0026,DR+d*.0005,7.82+f*.3,7.59+g*.3)["r4_gain"]
              for e,d,f,g in itertools.product((-1,1),repeat=4)]
    return dict(uniform_ellipsoid=m,corner_sensitivity_r4_gain=[min(extremal),max(extremal)],
                conditional_rotor_amplitudes=rotor(),
                positive_spherical_interior_perturbation=perturb(m["at_176"]["s"],7.59))


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=5e-9,abs_tol=1e-9)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    v=get()
    out=HERE/"independent_results.json"
    if args.check:
        assert same(v,json.loads(out.read_text(encoding="utf8")))
        print("PASS: volume moments, rotor factors, Barrett conversion, positive interior perturbations")
    else:
        out.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf8")
