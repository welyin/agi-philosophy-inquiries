"""Certify a positive finite ray source passing every old tetrahedral area calibration."""
import argparse
from fractions import Fraction as Q
import hashlib
from itertools import permutations, product
import json
from math import gcd, isqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORBITS = [(4,5,5),(1,3,3),(0,1,1),(0,0,1),(2,3,3),(1,1,4)]
SCALE = 10**27


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def vector(a,b):
    return tuple(x-y for x,y in zip(a,b))


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def canonical(v):
    factor = gcd(*v)
    return tuple(sorted((abs(x)//factor for x in v),reverse=True))


def old_normals(vertices):
    normals=[]
    for j in range(4):
        a,b,c=[v for i,v in enumerate(vertices) if i!=j]
        normals.append(cross(vector(b,a),vector(c,a)))
    # Registered outside facets and their copies reflected in each possible seam.
    all_normals=set()
    for j,mirror in enumerate(normals):
        for i,n in enumerate(normals):
            if i==j:
                continue
            reflected=[dot(mirror,mirror)*t-2*dot(mirror,n)*s for t,s in zip(n,mirror)]
            all_normals.update([canonical(n),canonical(reflected)])
    return sorted(all_normals)


def orbit(v):
    return sorted({tuple(x*s for x,s in zip(p,signs)) for p in permutations(v)
                   for signs in product((-1,1),repeat=3)})


def response(n, rays):
    """Outward enclosure of mean absolute cosine; incident one-side rate is half."""
    square = dot(n,n)*dot(rays[0],rays[0])
    floor = isqrt(square*SCALE**2)
    ceil = floor + (floor**2 != square*SCALE**2)
    mean = Q(sum(abs(dot(n,u)) for u in rays),len(rays))
    return mean*SCALE/ceil,mean*SCALE/floor


def inverse(matrix):
    size=len(matrix)
    a=[list(row)+[Q(k==j) for k in range(size)] for j,row in enumerate(matrix)]
    for k in range(size):
        pivot=next(i for i in range(k,size) if a[i][k])
        a[k],a[pivot]=a[pivot],a[k]
        a[k]=[x/a[k][k] for x in a[k]]
        for i in range(size):
            if i!=k:
                a[i]=[x-a[i][k]*y for x,y in zip(a[i],a[k])]
    return [row[size:] for row in a]


def calculate():
    vertices=json.loads((HERE.parent/"../archive_1818_1854/1828"/"inputs.json").read_bytes())["survey_vertices"]
    normals=old_normals(vertices)
    assert len(normals)==5
    rays=[orbit(v) for v in ORBITS]
    bounds=[[(Q(1),Q(1)) for _ in ORBITS]]
    bounds += [[response(n,r) for r in rays] for n in normals]
    a=[[(lo+hi)/2 for lo,hi in row] for row in bounds]
    radius=max(sum((hi-lo)/2 for lo,hi in row) for row in bounds)
    ainv=inverse(a)
    norm=max(sum(abs(x) for x in row) for row in ainv)
    rhs=[Q(1)]+[Q(1,2)]*len(normals)
    approx=[dot(row,rhs) for row in ainv]
    assert norm*radius<1
    error=norm*radius*max(abs(x) for x in approx)/(1-norm*radius)
    assert min(approx)-error>Q(39,1000) and error<Q(1,10**20)
    withheld=(0,1,1)
    interval=[response(withheld,r) for r in rays]
    lo=sum((w-error)*a for w,(a,b) in zip(approx,interval))/2
    hi=sum((w+error)*b for w,(a,b) in zip(approx,interval))/2
    assert Q(24095,100000)<lo<hi<Q(24096,100000)
    assert all(tuple(-x for x in u) in group for group in rays for u in group)
    return {"old_face_normal_orbits":normals,"source_orbits":ORBITS,"orbit_sizes":[len(t) for t in rays],
            "weights_rounded":[round(float(w),10) for w in approx],
            "all_exact_weights_positive":True,"certified_weight_error_lt":1e-20,
            "all_fitted_one_side_flux_per_density_speed":.25,
            "new_normal":[0,1,1],"new_one_side_flux_per_density_speed":round(float((lo+hi)/2),10),
            "relative_shortfall_percent":round(float(100*(1-4*(lo+hi)/2)),8)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=calculate()
    wire=json.dumps(data,indent=2)+"\n"
    target=HERE/"independent_results.json"
    if parser.parse_args().check:
        assert json.loads(target.read_bytes())==json.loads(wire)
    else:
        target.write_text(wire,encoding="utf8")
    print("1959 independent",hashlib.sha256(wire.encode()).hexdigest()[:12])
