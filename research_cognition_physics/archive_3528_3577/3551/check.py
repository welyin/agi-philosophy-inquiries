"""Exact two-body stress vertex in moving and rest frames; finite-duration filter."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def emission(n, beta, s, shear):
    w = math.sqrt(s)/2
    gamma = 1/math.sqrt(1-beta**2)
    east = np.array([-n[1],n[0],0.])
    east /= np.linalg.norm(east)
    cols = [east, np.cross(n, east)]
    def fields(direction, polarization):
        # Boost both momenta and four-polarizations. A nonzero epsilon^0 must be kept.
        energy = gamma*w*(1+beta*direction[2])
        p = w*direction.copy()
        p[2] = gamma*w*(direction[2]+beta)
        eps = polarization.copy()
        eps[2] *= gamma
        efield = energy*eps - gamma*beta*polarization[2]*p
        return efield, np.cross(p,eps)
    weights = 0.
    for a in cols:
        for b in cols:
            ea,ba=fields(n,a)
            eb,bb=fields(-n,b)
            vertex = 2*(ea@shear@eb+ba@shear@bb)
            weights += vertex**2
    return weights


def moments(limit):
    # Bound the omitted tail by integral x^(j-8) dx for j=2,3,4.
    nodes, weights=np.polynomial.legendre.leggauss(20)
    z=(np.arange(limit)[:,None]+(nodes+1)/2)*np.pi
    base=np.sinc(z/np.pi)**8
    return np.array([np.sum((base*z**j)@weights)*np.pi/2 for j in (2,3,4)])


def compute():
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    shear=np.diag([1.,-1,0])/math.sqrt(2)
    mu,weights=np.polynomial.legendre.leggauss(6)
    checks=[]
    for s in cfg['s_values']:
        for beta in cfg['boosts']:
            val=0.
            for z,w in zip(mu,weights):
                for phi in np.arange(12)*2*np.pi/12:
                    n=np.array([math.sqrt(1-z*z)*math.cos(phi),
                                math.sqrt(1-z*z)*math.sin(phi),z])
                    val+= w*emission(n,beta,s,shear)/24
            assert abs(val/s**2-2/5)<1e-12
            checks.append(dict(s=s,beta=beta,polarization_sum_angular_average=val))
    cutoff=cfg['moment_cutoff_pi']
    M=moments(cutoff)
    errors=np.array([(cutoff*np.pi)**(j-7)/(7-j) for j in (2,3,4)])
    assert np.max(abs(M-moments(cutoff//2)))<2e-9
    k=cfg['k']
    samples=[]
    for duration in cfg['pulse_durations']:
        w=8/duration
        coeff=np.array([4*k*k*w**3,4*k*w**4,w**5])/(40*np.pi)
        value=float(coeff@M)
        samples.append(dict(T=duration,signal=value,
                            fraction_of_initial=value/samples[0]['signal'] if samples else 1.,
                            quadrature_tail_bound=float(coeff@errors)))
    return dict(vertex_checks=checks, pulse_moments=M.tolist(), samples=samples)


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: verify(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): verify(a,b)
    else: assert math.isclose(x,y,abs_tol=2e-12,rel_tol=3e-10)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    path=HERE/'results.json'
    out=compute()
    if parser.parse_args().check:
        verify(out,json.loads(path.read_bytes()))
        print('3551 covariant vertices and compact time window verified')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(out,indent=2)+'\n')
