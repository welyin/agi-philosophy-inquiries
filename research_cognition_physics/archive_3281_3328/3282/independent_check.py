"""Character and monopole sums on all 24 faces of one open four-dimensional cell."""
import argparse
from itertools import combinations, product
import json
from math import cosh, exp, log, pi, sinh, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def boundary_matrix():
    # Each face has two fixed coordinates. Columns are the eight outward 3-faces.
    faces = [(u, i, v, j) for u, v in combinations(range(4), 2)
             for i, j in product(range(2), repeat=2)]
    boundary = np.zeros((24, 8), dtype=int)
    for row, (u, i, v, j) in enumerate(faces):
        for axis, side, other, other_side in ((u,i,v,j), (v,j,u,i)):
            side_sign = (-1)**axis*(2*side-1)
            in_cube = other-(other>axis)
            face_sign = (-1)**in_cube*(2*other_side-1)
            boundary[row, 2*axis+side] = side_sign*face_sign
    np.testing.assert_array_equal(np.sum(boundary, axis=1), np.zeros(24))
    return faces, boundary


def aligned_add(a, b):
    """Add centered polynomials whose array centers denote zero total charge."""
    if len(a)<len(b):
        a, b = b, a
    result = a.copy()
    offset = (len(a)-len(b))//2
    result[offset:offset+len(b)] += b
    return result


def height_sum(beta, source, boundary, cutoff):
    b = (boundary.T @ source).reshape(4, 2)
    coord = np.arange(-cutoff, cutoff+1)
    total = np.ones(1)
    for left, right in b:
        # s=h_left+h_right, v=h_left-h_right, so v and s have equal parity.
        sum_weight = np.exp(-(4*coord**2+(left+right)*coord)/(2*beta))
        diff_weight = np.exp(-(3*coord**2+(left-right)*coord)/(2*beta))
        parity_sum = np.array([diff_weight[coord%2==i].sum() for i in range(2)])
        total = np.convolve(total, sum_weight*parity_sum[coord%2])
    center = len(total)//2
    net = np.arange(8)  # One representative for shifts of all eight integer heights.
    return np.sum(total[center+net]*np.exp((net**2-source@source)/(2*beta)))


def defects(beta, boundary, source, cutoff):
    lap = boundary.T @ boundary
    pot = np.linalg.pinv(lap, hermitian=True) @ (boundary.T @ source)
    coord = np.arange(-cutoff, cutoff+1)
    excess = np.zeros(1, complex)
    for left, right in pot.reshape(4,2):
        pair = np.empty(2*cutoff+1, complex)
        for idx, s in enumerate(coord):
            v = coord[(coord-s)%2==0]
            # Remove the neutral local configuration explicitly to retain exp(-345) tails.
            if s==0:
                v = v[v!=0]
            angles = pi*((left+right)*s+(left-right)*v)
            pair[idx] = np.sum(np.exp(-2*pi*pi*beta*(s*s/16+v*v/12)+1j*angles))
        excess = aligned_add(aligned_add(excess, pair), np.convolve(excess, pair))
    answer = excess[len(excess)//2]
    assert abs(answer.imag) < max(1e-300, abs(answer.real)*1e-12)
    return float(answer.real)


def log_tail_bound(a, cutoff, prefactor):
    # Eight one-dimensional coordinates; discard the parity and sum constraints.
    return (prefactor+log(8)-a*cutoff**2-log(a*cutoff)+7*log(1+sqrt(pi/a)))/log(10)


def observables(faces):
    def face(label):
        vec = np.zeros(24, dtype=int)
        vec[faces.index(label)] = 1
        return vec
    lower, upper = face((2,0,3,0)), face((2,0,3,1))
    return {"xy":lower, "xy_tau_difference":lower-upper, "xy_tau_sum":lower+upper,
            "x_tau_matter_loop":face((1,0,2,0))}


def hopping_check(h):
    x0, x1, tl, tr = np.exp(1j*np.array([0.83, -0.47, 0.19, 0.51]))
    def kinetic(x):
        return np.array([[cosh(h), sinh(h)*x.conjugate()], [sinh(h)*x, cosh(h)]])
    def amplitude(lower, upper, left, right):
        return (kinetic(upper) @ np.diag([left,right]) @ kinetic(lower))[1,0]
    original = amplitude(x0,x1,tl,tr)
    np.testing.assert_allclose(original, sinh(h)*cosh(h)*(x0*tr+tl*x1))
    gl0, gr0, gl1, gr1 = np.exp(1j*np.array([-0.63,0.38,-0.07,0.92]))
    rotated = amplitude(gr0*x0/gl0,gr1*x1/gl1,gl1*tl/gl0,gr1*tr/gr0)
    np.testing.assert_allclose(rotated,gr1*original/gl0)


def calculate():
    cfg = json.loads((HERE/"independent_inputs.json").read_bytes())
    faces, boundary = boundary_matrix()
    lap = boundary.T @ boundary
    eigenvalues = np.linalg.eigvalsh(lap)
    np.testing.assert_allclose(eigenvalues, [0,6,6,6,6,8,8,8], atol=1e-13)
    tree_count = round(np.linalg.det(lap[1:,1:]))
    smooth = np.eye(24)-boundary @ np.linalg.pinv(lap, hermitian=True) @ boundary.T
    out = {"height_gram_nonzero_eigenvalues":[6]*4+[8]*3,
           "reduced_gram_determinant":tree_count,"couplings":{}}
    zero = np.zeros(24, dtype=int)
    cutoff = cfg["cutoff"]
    hopping_check(cfg["euclidean_hop_strength"])
    for beta in cfg["beta"]:
        denom = height_sum(beta,zero,boundary,cutoff)
        defect = defects(beta,boundary,zero,cutoff)
        prob = defect/(1+defect)
        harmonic_norm = (2*pi*beta)**3.5/sqrt(tree_count)
        np.testing.assert_allclose(denom, harmonic_norm*(1+defect), rtol=5e-13)
        row = {"character_normalized_partition":float(denom),"nonzero_monopole_probability":prob,
               "lowest_action_pair_weight":48*exp(-2*pi*pi*beta*7/24),
               "readouts":{}}
        for name, src in observables(faces).items():
            char = height_sum(beta,src,boundary,cutoff)/denom
            gaussian = exp(-(src @ smooth @ src)/(2*beta))
            twisted = defects(beta,boundary,src,cutoff)
            # The subtraction here compares equal-sized *defect weights*, never 1-epsilon.
            rel_loss = (defect-twisted)/(1+defect)
            assert 0 < rel_loss <= 2*prob
            np.testing.assert_allclose(char, gaussian*(1-rel_loss), rtol=5e-13)
            row["readouts"][name] = {"full":float(char),"smooth":gaussian,
                                    "fractional_loss":rel_loss}
        diff, add = (row["readouts"]["xy_tau_"+sign] for sign in ("difference","sum"))
        row["two_time_sine_flux"] = {
            "full":(diff["full"]-add["full"])/2, "smooth":(diff["smooth"]-add["smooth"])/2,
            "full_minus_smooth":(add["smooth"]*add["fractional_loss"]-
                                 diff["smooth"]*diff["fractional_loss"])/2}
        # Worst case over the four listed sources; include the zero source as well.
        bnorm = max(np.sum((boundary.T@s)**2) for s in observables(faces).values())
        row["max_height_sum_omitted_abs_log10_bound"] = log_tail_bound(
            1/beta,cutoff,(49+bnorm/2)/(2*beta))
        row["max_defect_sum_omitted_abs_log10_bound"] = log_tail_bound(pi*pi*beta/8,cutoff,0)
        h = cfg["euclidean_hop_strength"]
        one_path = (sinh(h)*cosh(h))**2
        loop = row["readouts"]["x_tau_matter_loop"]["full"]
        row["valence_probe"] = {"single_path_squared_weight":one_path,
                              "two_paths_squared_weight":2*one_path*(1+loop),
                              "opposite_phase_squared_weight":2*one_path*(1-loop)}
        out["couplings"][str(beta)] = row
    return out


def compare(got, saved):
    if isinstance(got, dict):
        assert got.keys()==saved.keys()
        for name in got:
            compare(got[name],saved[name])
    else:
        np.testing.assert_allclose(got,saved,rtol=3e-11,atol=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    data=calculate()
    out=HERE/"independent_results.json"
    if check:
        compare(data,json.loads(out.read_bytes()))
        print("3282 independent: open 4-cell partition, four Wilson sources and two matter paths verified")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
