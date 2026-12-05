"""Independent finite layer, physical sheet normalization, and collision table tests."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def integrate(fn,a,b):
    nodes,w=np.polynomial.legendre.leggauss(48)
    return (b-a)/2 * (w @ np.array([fn((a+b)/2+(b-a)*x/2) for x in nodes]))


def close(x,y,tol=2e-12):
    np.testing.assert_allclose(x,y,rtol=tol,atol=tol)


def run():
    r,b,x,alpha,sigma=2.3,-0.83,0.76,0.71,0.19
    e=-4*np.pi*r*r*b*sigma
    ideal=-alpha*e/(4*np.pi*r)
    rows=[]
    for width in [0.22,0.11,0.055,0.0275]:
        freq=np.sqrt(alpha*sigma/width)
        def radius(v):
            return r*np.cos(freq*v)+x*np.sin(freq*v)/freq
        def vel(v):
            return -r*freq*np.sin(freq*v)+x*np.cos(freq*v)
        measured=-b*(vel(width)-x)
        close(measured,b*integrate(lambda s:alpha*sigma/width*radius(s),0,width))
        # Evaluate a covariantly normalized sheet from discrete smooth volume layers.
        # delta(t+r_phys) = e^-y delta(2lambda) in boosted affine time.
        for y in [-0.47,0.32]:
            lboost=np.exp(y)
            b_prime=b/lboost
            density=sigma*lboost
            close(-4*np.pi*r*r*b_prime*density, e)
            close(b_prime*alpha*r*density, ideal)
        # A legal different transverse expansion makes the null focusing alone inconclusive.
        end_b=b+0.032
        alt=-end_b*vel(width)+b*x
        close(alt-measured, -(end_b-b)*vel(width))
        rows.append({"width":width,"delta_chi":round(measured,10),
                     "absolute_thin_layer_error":round(abs(measured-ideal),10)})
    assert all(a["absolute_thin_layer_error"]>z["absolute_thin_layer_error"] for a,z in zip(rows,rows[1:]))
    K,chi0,kappa=0.36,1.2,0.51
    mu,nu=0.29,0.37
    table=lambda m,c:m+c-kappa*m*c
    chi=lambda m:chi0*np.exp(-K*integrate(lambda y:1/(1-kappa*y),0,m)/chi0)
    close(chi(table(mu,nu))*chi0,chi(mu)*chi(nu))
    close(chi(mu),chi0*(1-kappa*mu)**(K/(chi0*kappa)))
    hold=-K*chi(mu)/(chi0*(1-kappa*mu))
    assert abs(hold+K) > 0.01
    # Nonparametric smooth choice matching both slopes, values, and v at two sites.
    def bump(m): return 0.35*m*m*(m-mu)**2
    def deriv(m): return 0.70*m*(m-mu)*(2*m-mu)
    def candidate(m): return chi0-K*m+bump(m)
    def v(m): return -K*candidate(m)/(chi0*(-K+deriv(m)))
    for m in (0,mu):
        close(-K+deriv(m),-K)
        close(candidate(m),chi0-K*m)
        close(v(m),(chi0-K*m)/chi0)
    for m in [mu/2,mu,0.42]:
        close(candidate(m),chi0*np.exp(-K*integrate(lambda c:1/v(c),0,m)/chi0))
    assert candidate(mu/2) != chi0-K*mu/2
    return {"checks":"PASS","thin_limit":round(ideal,10),"finite_layers":rows,
            "collision_table_other_site_slope":round(hold,10),
            "finitely_many_slope_matches_leave_smooth_tables_free":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(run(),indent=2)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes()==data
    else:
        with path.open("xb") as f:f.write(data)
    print("2767 independent verified",hashlib.sha256(data).hexdigest()[:12])
