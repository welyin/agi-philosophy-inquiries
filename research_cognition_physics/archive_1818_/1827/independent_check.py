"""Check a closed radar boundary and the six physical pair-angle effects."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations, permutations, product
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "archive_1234_1280" / "1237" / "check.py"
PAIR = HERE.parent / "1823" / "check.py"
OUT = HERE / "independent_results.json"
TOL = 2e-11
FACES4 = ("SAB", "SBC", "SCA", "ABC")
FACES6 = ("SAB", "SBC", "SCA", "PAB", "PAC", "PBC")


def close(a, b):
    np.testing.assert_allclose(a, b, atol=TOL, rtol=0)


def rounded(value):
    return round(float(value), 10)


def radar_shell(d, eta=0.01):
    # A cap hinged around AB. Sending and returning use static straight edges,
    # reciprocal unit signal speed, one calibrated clock and calibrated delays.
    r = math.sqrt(3)/2
    cos_phi = 1-d*d/(2*r*r)
    vertices = {name: np.array(position) for name, position in {
        "A": (-.5, 0, 0), "B": (.5, 0, 0), "C": (0, r, 0),
        "S": (0, r/3, -math.sqrt(2/3)),
        "P": (0, r*cos_phi, r*math.sqrt(1-cos_phi*cos_phi)),
    }.items()}
    center = (vertices["A"]+vertices["B"]+vertices["C"])/3

    def measure_shell(faces):
        area = 0.
        normals = []
        area_vectors = []
        edges = {}
        for face in faces:
            x, y, z = [vertices[i] for i in face]
            for a, b in combinations(face, 2):
                edge = "".join(sorted((a, b)))
                edges[edge] = edges.get(edge, 0) + 1
            raw = np.cross(y-x, z-x)
            # For the tetrahedron the base contains center. Use an interior
            # point displaced towards the southern apex.
            interior = .9*center + .1*vertices["S"]
            if np.dot(raw, x-interior) < 0:
                raw = -raw
            lengths = np.array([np.linalg.norm(x-y), np.linalg.norm(x-z), np.linalg.norm(y-z)])
            close(sum(abs(lengths - 1) < TOL) >= 2, True)
            ll = np.sort(lengths)
            assert ((1+eta)*ll[-1])**2 < (1-eta)**2 * (ll[0]**2+ll[1]**2)
            # Reconstruct by unsynchronised, common-unit local round trips.
            times = 2*lengths
            a, b, c = times/2
            g12 = (a*a+b*b-c*c)/2
            from_radar = math.sqrt((a*b)**2-g12*g12)/2
            close(from_radar, np.linalg.norm(raw)/2)
            area += from_radar
            area_vectors.append(raw/2)
            normals.append(raw/np.linalg.norm(raw))
        assert all(value == 2 for value in edges.values())
        close(np.sum(area_vectors, axis=0), np.zeros(3))
        return area, normals, edges

    a4, _, _ = measure_shell(FACES4)
    a6, n6, edges = measure_shell(FACES6)
    close(a4, math.sqrt(3))
    close(a6, 4*(math.sqrt(3)/4) + .5*d*math.sqrt(4-d*d))
    close(np.linalg.norm(vertices["C"] - vertices["P"]), d)
    ratio = a6/a4
    scale = ((1+eta)/(1-eta))**2
    n = np.array(n6)
    gram = n @ n.T
    rms = np.sqrt(np.mean([(gram[i,j]+.2)**2 for i, j in combinations(range(6),2)]))
    return {"active_faces_before_after": [4, 6], "closed_six_face_edges": len(edges),
            "measured_CP_length": rounded(d), "radar_area_four": rounded(a4),
            "radar_area_six": rounded(a6), "held_out_ratio": rounded(ratio),
            "one_percent_ratio_window": [rounded(ratio/scale), rounded(ratio*scale)],
            "pair_cosine_RMS_from_quantum": rounded(rms)}


def pair_gram():
    prev = runpy.run_path(str(PAIR))
    old = runpy.run_path(str(OLD))
    bases = prev["embed_pairs"](old)
    _, w0, rotations, _ = old["carrier"]()
    # Reconstruct the actual original differentiated terminal state.
    one = np.array([[.5, .5j], [-.5j, .5]])
    spread = sum(rot @ w0 @ one @ w0.conj().T @ rot.conj().T for rot in rotations)/len(rotations)
    close(spread, np.eye(5)/5)
    gram = np.eye(6)
    for (i, j), w in bases.items():
        effect = w @ w.conj().T
        t = (np.eye(5)-4*effect)/3
        close(np.linalg.eigvalsh(t), [-1, -1, 1/3, 1/3, 1/3])
        close(np.trace(spread @ effect), .4)
        close(np.trace(spread @ t @ t), 7/15)
        gram[i,j] = gram[j,i] = float(np.trace(spread @ t).real)
    close(np.linalg.eigvalsh(gram), [0] + [6/5]*5)
    cube = np.vstack([np.eye(3), -np.eye(3)])
    ordinary = cube @ cube.T
    close(np.linalg.norm(ordinary-gram)**2, 24/5)
    averaged = sum(ordinary[np.ix_(p,p)] for p in permutations(range(6)))/720
    close(averaged, gram)
    # Any antipodal pair conflicts with each third face in a literal
    # per-shot interpretation of the two projective eigenvalues.
    minimum_sum = min(abs(a+b) for a,b in product((-1, 1/3), repeat=2))
    eps = (7-math.sqrt(33))/12
    close(minimum_sum, 2/3)
    close(math.sqrt(2*eps), minimum_sum-2*eps)
    return {"actual_pair_readers": len(bases), "actual_terminal_permutations": len(rotations),
            "singlet_probability": "2/5", "dimensionless_pair_mean": "-1/5",
            "dimensionless_pair_second_moment": "7/15", "mean_gram_rank": 5,
            "unit_3D_normals_minimum_RMS": "2/5", "cube_permutation_mean_recovers": True,
            "deterministic_cosine_sensor_error_threshold": rounded(eps)}


def calculate():
    regular = radar_shell(1.)
    tilted = radar_shell(math.sqrt(.4))
    assert regular["one_percent_ratio_window"][0] > tilted["one_percent_ratio_window"][1]
    return {"schema": 1, "regular": regular, "tilted": tilted, "pair_gram": pair_gram()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calculate()
    if args.check:
        if results != json.loads(OUT.read_bytes()):
            raise SystemExit("Stored independent results differ.")
    else:
        OUT.write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
    print("1827 independent PASS", sha256(json.dumps(results, sort_keys=True).encode()).hexdigest()[:12])
