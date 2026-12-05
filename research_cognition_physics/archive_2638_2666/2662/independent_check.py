"""Symmetric wall transmission and a nonzero degenerate Maxwell mixing matrix."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def shapes(x,y):
    a = .9
    c = np.cos(6*np.pi*y)
    k = 2*np.pi
    q = (2*a-a*c)*x*(1-x)/2 + (-1-a+c)*(np.cos(k*x)-1)/k**2
    qbar = a*x*(1-x)+(1+a)*(1-np.cos(k*x))/k**2
    qbar_x = a*(1-2*x)+(1+a)*np.sin(k*x)/k
    return q,qbar,qbar_x


def fields(mode,x,y):
    m,n = mode
    X,Y = np.pi*m*x,np.pi*n*y
    norm = np.hypot(m,n)
    return (np.sin(X)*np.sin(Y), n/norm*np.sin(X)*np.cos(Y),
            -m/norm*np.cos(X)*np.sin(Y))


def work(a,b,order):
    nodes,weights = np.polynomial.legendre.leggauss(order)
    u,weights = (nodes+1)/2,weights/2
    x,y = np.meshgrid(u,u,indexing="ij")
    weights_2d = np.outer(weights,weights)
    q,qbar,dqbar = shapes(x,y)
    ea,xa,ya = fields(a,x,y)
    eb,xb,yb = fields(b,x,y)
    pressure_y_side = 2*fields(a,x,0.)[1]*fields(b,x,0.)[1]
    side = np.sum(weights_2d*2*pressure_y_side*q)
    rho = 2*(ea*eb+xa*xb+ya*yb)
    tzz,tyy,txy = rho-4*ea*eb,rho-4*ya*yb,-2*(xa*yb+xb*ya)
    cap = -np.sum(weights_2d*q*tzz)
    volume = np.sum(weights_2d*(2*(y-.5)*dqbar*txy + 2*qbar*tyy - q*tzz))
    # Side relation uses both opposite walls, whose products agree for the like-y-parity pair.
    if (a[1]+b[1])%2==0:
        assert abs(volume-(side+cap))<2e-11
    return side,cap,volume


def run():
    pair = [(1,3),(3,1)]
    matrix = np.array([[work(a,b,52)[2] for b in pair] for a in pair])
    coarse = np.array([[work(a,b,32)[2] for b in pair] for a in pair])
    assert np.max(abs(coarse-matrix))<1e-10
    side,cap,off = work(*pair,70)
    exact = -69/(200*np.pi**2)
    assert abs(side-exact)<1e-12 and abs(cap)<1e-14 and abs(off-exact)<1e-12
    assert abs(work((2,1),(1,2),52)[2])<1e-13
    splitting = np.sqrt((matrix[0,0]-matrix[1,1])**2+4*off**2)
    max_conversion = 4*off**2/splitting**2
    theta = .25
    fixed_conversion = max_conversion*np.sin(splitting*theta/2)**2
    h,eps = .125,.002
    bound = 2.7/8+2.9/(2*np.pi**2)
    assert 1-eps*bound/h>.99
    return dict(degenerate_modes=pair, thickness_over_L=h, trial_deformation=eps,
                dimensionless_work_matrix=np.round(matrix,10).tolist(),
                cross_from_sides=round(float(side),10), cross_from_caps=round(float(cap),10)+0.,
                protected_210_120_cross=0., exact_cross=round(float(exact),10),
                quadrature_32_vs_52=round(float(np.max(abs(coarse-matrix))),12),
                frozen_two_mode_max_probability=round(float(max_conversion),10),
                probability_at_lambda_t_over_hbar_quarter=round(float(fixed_conversion),10),
                jacobian_analytic_lower_bound=round(float(1-eps*bound/h),10))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    encoded=json.dumps(run(),indent=2)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        if json.loads(target.read_text(encoding="utf-8"))!=json.loads(encoded):
            raise SystemExit("stored result differs")
    else:
        target.write_text(encoded,encoding="utf-8")
    print("2662 independent PASS",hashlib.sha256(encoded.encode()).hexdigest()[:12])
