"""Numerical boundary degree for 3 finite words built from a kinked echo."""

import argparse
import hashlib
from itertools import permutations, product
import json
import math
from pathlib import Path

import numpy as np


DELTA = 1/2048
RADIUS = 1/16
I = np.eye(2,dtype=complex)
PAULI = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])


def rotation(n,angle):
    return math.cos(angle)*I-1j*math.sin(angle)*np.einsum("a,aij->ij",n,PAULI)


def vector(U):
    return np.real(0.5j*np.einsum("aij,ji->a",PAULI,U))


def lift(q):
    return q[0]*I -1j*np.einsum("a,aij->ij",q[1:],PAULI)


def qmul(a,b):
    return np.r_[a[0]*b[0]-(a[1:]@b[1:]),a[0]*b[1:]+b[0]*a[1:]+np.cross(a[1:],b[1:])]


def route(u,alternative=False):
    alpha = math.asin(math.sin(DELTA/2)/math.sin(math.pi/4))*u
    beta = 0.7*math.sqrt(u)+1.3*(abs(u-0.37)-0.37)+0.4*math.sin(9*u)
    U = rotation([0,1,0],alpha)@rotation([0,0,1],beta)
    return rotation([1,0,0],0.29)@U if alternative else U


def moved(u,alternative=False):
    C = route(u, alternative)
    return C.conj().T@rotation([0,0,1],math.pi/4)@C


def step(u):
    U = moved(0).conj().T@moved(u)
    return np.r_[np.trace(U).real/2,vector(U)]


def cliffords():
    for perm in permutations(range(3)):
        for signs in product((-1,1),repeat=3):
            Q = np.eye(3)[:,perm]*signs
            if np.linalg.det(Q)>0:
                yield Q


def run():
    tip = step(1)
    n = tip[1:]/math.sin(DELTA)
    assert abs(np.linalg.norm(n)-1)<1.e-12
    orbit = list(cliffords())
    assert np.allclose(sum(np.outer(c@n,c@n) for c in orbit)/24,np.eye(3)/3)
    # A first axis may be fixed, because a common Clifford just rotates the chart.
    _,B,C = max((abs(np.linalg.det(np.column_stack((n,b@n,c@n)))),i,j)
                for i,b in enumerate(orbit) for j,c in enumerate(orbit))
    cs = [np.eye(3),orbit[B],orbit[C]]
    V = np.column_stack([c@n for c in cs])
    assert abs(np.linalg.det(V))>=math.sqrt(2)/3-1.e-12
    assert np.linalg.svd(V,compute_uv=False)[-1]>2*math.sqrt(2)/9-1.e-12

    def chart(t):
        out = np.array([1.,0,0,0])
        for angle,c in zip(t,cs):
            m,f = divmod(abs(angle),DELTA)
            part = qmul(np.r_[math.cos(m*DELTA),math.sin(m*DELTA)*n],step(f/DELTA))
            if angle<0:
                part[1:]*=-1
            out = qmul(np.r_[part[0],c@part[1:]],out)
        return out

    def solid(p,q,r):
        u,v,w = np.linalg.norm([p,q,r],axis=1)
        return 2*math.atan2(p@np.cross(q,r),u*v*w+(p@q)*w+(q@r)*u+(r@p)*v)

    targets = [np.zeros(3),np.array([0.006,-0.004,0.005]),
               np.array([-0.005,0.007,0.002])]
    totals = np.zeros(len(targets))
    largest = 0.
    triangles = 0
    N = 8
    for signs in product((-1,1),repeat=3):
        values = {}
        # Octahedral boundary with vertices radially lifted to the fixed sphere.
        for a in range(N+1):
            for b in range(N+1-a):
                t = np.array(signs)*np.array([a,b,N-a-b])
                t = RADIUS*t/np.linalg.norm(t)
                u = chart(t)
                assert u[0]>0
                largest = max(largest,np.linalg.norm(u[1:]-V@t))
                values[a,b] = u[1:]
        def add(keys):
            nonlocal triangles
            triangles += 1
            for k,y in enumerate(targets):
                totals[k] += np.prod(signs)*solid(*(values[key]-y for key in keys))
        for a in range(N):
            for b in range(N-a):
                add(((a,b),(a+1,b),(a,b+1)))
                if a+b+1<N:
                    add(((a+1,b),(a+1,b+1),(a,b+1)))
    degrees = np.rint(totals/(4*math.pi)).astype(int)
    assert np.allclose(totals/(4*math.pi),degrees) and np.all(abs(degrees)==1)
    theory_error = 1.5*RADIUS**2+6*DELTA
    assert largest<=theory_error
    radius = 2*math.sqrt(2)/9*RADIUS-theory_error
    assert radius>0.01 and all(np.linalg.norm(y)<0.01 for y in targets)
    a,b = (lift(step(u)) for u in (0.25,0.8))
    comm = np.linalg.norm(a@b-b@a,ord=2)
    assert comm>1.e-9
    # Relative trace distance of the two Choi states for different routes to a label.
    direct,other = moved(0.7),moved(0.7,True)
    difference = math.sqrt(max(0.,1-abs(np.trace(direct.conj().T@other)/2)**2))
    assert difference>0.3
    return dict(round=2682, excursion=DELTA,parameter_radius=RADIUS,
                rigorous_covered_radius_lower=round(radius,10),
                normalized_axis_determinant=round(abs(np.linalg.det(V)),10),
                chart_error_bound=theory_error,largest_sampled_chart_error=round(largest,10),
                boundary_triangles=triangles,targets=[list(y) for y in targets],
                numerical_degrees=[int(k) for k in degrees],
                noncommutation_norm=float(f"{comm:.7g}"),
                alternate_route_bell_distance=round(difference,10),
                one_chunk_curve_uses=3*(math.ceil(RADIUS/DELTA)+1),
                arbitrary_SU2_chunks=315)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = run()
    path = Path(__file__).with_name("independent_results.json")
    payload = json.dumps(data,indent=2)+"\n"
    if args.check:
        if data != json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("2682 independent results differ")
    else:
        path.write_text(payload,encoding="utf8")
    print("2682 independent PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
