import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = "independent_results.json"

def exchange(r, cosine, lengths, moments, point):
    a,b = lengths
    product = np.prod(moments)
    if point:
        coef = product*(1-3*cosine**2)
        return coef/r**3,-3*coef/r**4
    j = dj = 0.
    for s in (-1,1):
        for t in (-1,1):
            c = (t*b-s*a)/2
            gap2 = r*r+2*r*c*cosine+c*c
            j += s*t / np.sqrt(gap2)
            dj -= s*t*(r+c*cosine)/gap2**1.5
    return product*j/(a*b), product*dj/(a*b)


def sample(cfg,r,cosine,beta,point):
    x = np.array([[0,1.],[1.,0]])
    z = np.diag([-1.,1.])
    op = np.kron(x,x)
    j,dj = exchange(r,cosine,cfg["lengths"],cfg["moments"],point)
    a,b = cfg["gaps"]
    h = (a*np.kron(z,np.eye(2))+b*np.kron(np.eye(2),z))/2+j*op
    en,u = np.linalg.eigh(h)
    p = np.exp(-beta*(en-en[0]))
    free = en[0]-np.log(p.sum())/beta
    corr = (p/p.sum()) @ np.diag(u.T @ op @ u)
    return free,-dj*corr,j,dj


def compute(cfg):
    rows = []
    r0,r1 = cfg["compression"]
    for beta in cfg["betas"]:
        for point in (False,True):
            fn = lambda r: sample(cfg,r,cfg["cosine"],beta,point)
            start,finish = fn(r0),fn(r1)
            ds = 1.e-5
            np.testing.assert_allclose(start[1],(fn(r0-ds)[0]-fn(r0+ds)[0])/(2*ds),
                                       atol=2.e-10)
            x,w = np.polynomial.legendre.leggauss(18)
            work = -(r1-r0)/2*sum(wi*fn((r0+r1)/2+xi*(r1-r0)/2)[1] for xi,wi in zip(x,w))
            np.testing.assert_allclose(work,finish[0]-start[0],atol=1.e-12)
            rows.append(dict(beta=beta,point=int(point),start_j=start[2],slope=start[3],
                             real_outward_force=start[1],isothermal_compression_work=work))
    a,b = cfg["lengths"]
    moments = cfg["moments"]; r = r0
    exact,_ = exchange(r,1/np.sqrt(3),[a,b],moments,False)
    approx = (7/18)*np.prod(moments)*(a*a+b*b)/r**5
    z = (a+b)/(2*r)
    bound = 4*np.prod(moments)/(a*b*r)*z**6/(1-z*z)
    assert abs(approx-exact)<bound
    return {"samples":rows,"magic_angle_exact":exact,"magic_angle_fourth_order":approx,
            "higher_multipole_bound":bound}

def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for x, y in zip(actual, saved):
            compare(x, y)
    else:
        np.testing.assert_allclose(actual, saved, rtol=2e-7, atol=1e-8)


if __name__ == "__main__":
    result = compute({"lengths":[0.65,0.35],"moments":[2.7,3.2],"gaps":[2,1.4],"betas":[0.4,2],"cosine":0.6,"compression":[1.75,1.71]})
    output = HERE / OUTPUT
    if "--check" in sys.argv:
        compare(result, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
