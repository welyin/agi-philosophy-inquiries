"""Certify three actual path menus across a closed triangular material boundary."""
import argparse
from collections import Counter, deque
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
TETRA = list(combinations(range(4), 3))
FIXTURES = (
    ((1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1)),
    ((0,0,0), (2,0,0), (0,1,0), (2,1,1)),
)


def difference(x, y):
    return tuple(a-b for a,b in zip(x,y))


def dot(x, y):
    return sum(a*b for a,b in zip(x,y))


def cross(x, y):
    return tuple(x[(i+1)%3]*y[(i+2)%3]-x[(i+2)%3]*y[(i+1)%3] for i in range(3))


def squared(x):
    return dot(x,x)


def closed_complex(faces):
    edges = Counter(e for tri in faces for e in combinations(sorted(tri),2))
    assert set(edges.values()) == {2}
    adj = {i:{j for j,t in enumerate(faces) if j!=i and len(set(tri)&set(t))==2}
           for i,tri in enumerate(faces)}
    active, queue = {0}, deque([0])
    while queue:
        for j in adj[queue.popleft()]-active:
            active.add(j)
            queue.append(j)
    assert len(active)==len(faces)
    return len(set(v for t in faces for v in t)),len(edges),len(faces)


def test_face(points, face):
    i = next(i for i in range(4) if i not in face)
    apex = points[i]
    a, b, c = [points[j] for j in face]
    n = cross(difference(b,a),difference(c,a))
    v = difference(apex,a)
    scale = F(dot(n,v),squared(n))
    assert scale != 0
    mirror = tuple(x-2*scale*y for x,y in zip(apex,n))
    h2 = scale**2*squared(n)
    assert squared(difference(mirror,apex))==4*h2
    all_points = [*points, mirror]
    cap = [(*edge,4) for edge in combinations(face,2)]
    exposed = [f for f in TETRA if f!=face]+cap
    assert closed_complex(exposed)==(5,9,6)
    seam_distance = []
    for j,k in combinations(face,2):
        p, q = points[j], points[k]
        edge = difference(q,p)
        t = max(0,min(1,F(dot(difference(apex,p),edge),squared(edge))))
        foot = tuple(value+t*d for value,d in zip(p,edge))
        ds = squared(difference(apex,foot))
        assert ds==squared(difference(mirror,foot))
        seam_distance.append(ds)
        old_n = cross(edge,difference(apex,p))
        new_n = cross(edge,difference(mirror,p))
        assert squared(old_n)==squared(new_n)
        assert squared(difference(all_points[4],p))==squared(difference(apex,p))
    distances = (4*h2,4*min(seam_distance),4*min(squared(difference(apex,points[j])) for j in face))
    assert distances==tuple(sorted(distances))
    return tuple(str(F(d)) for d in distances)


def run():
    assert closed_complex(TETRA)==(4,6,4)
    tests = [[test_face(points,face) for face in TETRA] for points in FIXTURES]
    assert set(tests[0])=={("64/3","24","32")}
    assert tests[1][0]==("4","36/5","8")
    # Smallest symmetric fractional error for nonoverlapping regular surface and bulk windows.
    # Values below avoid attaching a floating witness to this exact test.
    error = F(1,50)
    assert F(64,3)*(1+error)**2 < F(24)*(1-error)**2
    assert F(24)*(1+error)**2 < F(32)*(1-error)**2
    return {"distance_order":["bulk_chord_squared","fastest_surface_squared","edge_network_squared"],
            "exact_material_geometries":[[list(case) for case in group] for group in tests],
            "old_and_final_counts_VEF":[[4,6,4],[5,9,6]],
            "certified_relative_distance_error_for_regular_separation":"1/50",
            "unit":"fixture Cartesian length; common speed, fixed rest frame and zero or calibrated delays"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result=run()
    out=HERE/"independent_results.json"
    if args.check:
        if result!=json.loads(out.read_bytes()):
            raise ValueError("Geometry or channel check changed")
    else:
        with out.open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(result,indent=2)+"\n")
    print("1828 independent PASS",sha256(out.read_bytes()).hexdigest()[:12])
