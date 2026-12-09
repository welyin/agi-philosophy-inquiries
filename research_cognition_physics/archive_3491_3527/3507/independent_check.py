"""Two physical plaquettes sharing sites, a bond and half-filled Hubbard matter."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
# Row-major sites. The two upper horizontal bonds carry the internal pi signs.
EDGES = [(0,1,-1),(1,2,-1),(3,4,1),(4,5,1),(0,3,-1),(1,4,-1),(2,5,-1)]
MASS_DEFICIT = 1.4*.3278233-.1606813


def build():
    configurations = [x for x in range(64) if x.bit_count()==3]
    pair = [a|(b<<6) for a in configurations for b in configurations]
    index = {a:i for i,a in enumerate(pair)}
    n = len(pair)
    edges = np.zeros((len(EDGES),n,n))
    dip = np.zeros((3,n))
    double = np.zeros(n)
    for c,s in enumerate(pair):
        up,down = s&63,s>>6
        double[c] = (up&down).bit_count()
        for k in range(6):
            charge = ((up>>k)&1)+((down>>k)&1)-1
            dip[:,c] += np.array([k%3-1,k//3-.5,abs(k%3-1)])*charge
        for j,(a,b,sign) in enumerate(EDGES):
            for shift in (0,6):
                k,l = a+shift,b+shift
                if not s&(1<<k) or s&(1<<l):
                    continue
                t = s^(1<<k)
                fermion_sign = (-1)**((s&((1<<k)-1)).bit_count()+(t&((1<<l)-1)).bit_count())
                edges[j,index[t|(1<<l)],c] = sign*fermion_sign
    return edges,dip,double


def one_particle(left,right):
    h = np.zeros((6,6),complex)
    for j,(a,b,sign) in enumerate(EDGES):
        phi = {2:left,3:right}.get(j,0.)
        h[b,a] = sign*np.exp(1j*phi)
        h[a,b] = h[b,a].conjugate()
    return h


def loop_moments():
    out = []
    angles = np.arange(12)*2*np.pi/12
    for n in (4,6,8):
        coef = np.zeros(2,dtype=complex)
        for a in angles:
            for b in angles:
                moment = np.linalg.eigvalsh(one_particle(a,b))**n
                coef += moment.sum()*np.exp(-1j*np.array([a+b,a-b]))
        out.append((2*coef.real/len(angles)**2).tolist())
    assert np.allclose(out[:2],[[0,0],[12,0]],atol=1e-9)
    return out


def sample(u,edges,dip,double):
    single = edges.sum(axis=0)
    h = single+single.T+np.diag(u*double)
    e,v = np.linalg.eigh(h)
    ground = v[:,0]
    costs = e[1:]-e[0]
    assert min(costs)>.01
    # Both current matrix elements carry i. Store their real coefficients.
    applied = [(edges[i]-edges[i].T)@ground for i in (2,3)]
    j = v[:,1:].T@np.array(applied).T
    contact = np.diag([-2*ground@edges[i]@ground for i in (2,3)])
    curvature = contact-2*j.T@(j/costs[:,None])
    d = v[:,1:].T@(dip*ground).T
    polar = 2*d.T@(d/costs[:,None])
    assert abs(curvature[0,0]-curvature[1,1])<1e-10 and abs(polar[0,1])<1e-10
    common = curvature.sum()
    opposed = curvature.trace()-2*curvature[0,1]
    net = common-1.4*(polar[0,0]+polar[1,1])
    right_angle_electric = (polar[0,0]+polar[2,2])/2+polar[1,1]
    right_angle_net = curvature.trace()-1.4*right_angle_electric
    if u==0:
        def lowest(p,q):
            return 2*np.linalg.eigvalsh(one_particle(p,q))[:3].sum()
        s = .002
        k12 = (lowest(s,s)-lowest(s,-s)-lowest(-s,s)+lowest(-s,-s))/(4*s*s)
        assert abs(k12-curvature[0,1])<2e-7
    return dict(U=u,spin_allowed_gap=costs[0],single_face=curvature[0,0],cross_flux=curvature[0,1],
                uniform_B=common,opposed_B=opposed,electric_long_short=polar.diagonal()[:2].tolist(),strip_net=net,
                outer_columns_polarizability=polar[2,2],right_angle_net=right_angle_net,
                right_angle_orbitals=36*MASS_DEFICIT/right_angle_net if right_angle_net>0 else None,
                cubic_net_per_occupied=net/18,cubic_net_per_spin_orbital=net/36,
                required_spin_orbitals_continuous=36*MASS_DEFICIT/net if net>0 else None)


def run():
    data = build()
    # 18 strips (three copies of each of the six cubic orientations).
    grid = np.linspace(8.,10.,11)
    rows = [sample(u,*data) for u in grid]
    # The Hubbard term has 0 <= D <= 3, hence adjacent gaps are 3-Lipschitz in U.
    gap_floor = min(r["spin_allowed_gap"] for r in rows)-3*(grid[1]-grid[0])/2
    assert gap_floor>.07
    lo,hi = 8.,10.
    assert 6*rows[0]["strip_net"]>MASS_DEFICIT>6*rows[-1]["strip_net"]
    for _ in range(20):
        mid = (lo+hi)/2
        if 6*sample(mid,*data)["strip_net"]>MASS_DEFICIT:
            lo = mid
        else:
            hi = mid
    return dict(orbitals_per_strip=12,occupied_per_strip=6,balanced_orientations=6,
                archived_host_deficit=MASS_DEFICIT,moments=loop_moments(),
                matching_18_strips=dict(orbitals=216,occupied=108,U_bracket=[lo,hi],
                                        absolute_Sz0_gap_lower_estimate=gap_floor),
                rows=[sample(u,*data) for u in (0.,4.,6.,7.2,8.,10.,12.,16.,24.)])


def close(x,y):
    if x is None: return y is None
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,abs_tol=2e-8,rel_tol=2e-8)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    output = run()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert close(output,json.loads(path.read_bytes()))
        print("3507 independent OK: shared ladder, two fluxes, two dipoles and resource accounting")
    else:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
