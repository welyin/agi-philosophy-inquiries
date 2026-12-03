"""Calibrate the neutral, fast-equilibrated baryon response using exact rational arithmetic."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_bytes())
BASE = json.loads((HERE / INPUT["upstream_material"]).read_bytes())
OLD = json.loads((HERE / INPUT["upstream_holdout"]).read_bytes())


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def solve(matrix, data):
    rows = [list(map(F, row)) + [F(rhs)] for row, rhs in zip(matrix, data)]
    for i in range(len(rows)):
        pivot = next(j for j in range(i, len(rows)) if rows[j][i])
        rows[i], rows[pivot] = rows[pivot], rows[i]
        factor = rows[i][i]
        rows[i] = [v/factor for v in rows[i]]
        for j, row in enumerate(rows):
            if i != j:
                rows[j] = [v-row[i]*w for v, w in zip(row, rows[i])]
    return [row[-1] for row in rows]


def covariance(k, x, y):
    return dot(x, [dot(row, y) for row in k])


def diagonal_proof(k):
    # LDL^T both proves positivity and gives a finite covariance realisation.
    a = [row.copy() for row in k]
    columns = []
    for i in range(len(k)):
        d = a[i][i]
        assert d > 0
        col = [F(0)]*i+[a[j][i]/d for j in range(i, len(k))]
        columns.append((d,col))
        for j in range(i+1,len(k)):
            for l in range(i+1,len(k)):
                a[j][l] -= d*col[j]*col[l]
    assert all(sum(d*col[j]*col[l] for d,col in columns)==k[j][l]
               for j in range(len(k)) for l in range(len(k)))
    return [d for d, _ in columns]


def fmt(values):
    return [str(x) for x in values]


def run():
    labels = BASE["labels"]
    dim = len(labels)
    w = list(map(F,BASE["susceptibility_units_T2_over_6"]))
    y = [F(i,6) for i in BASE["hypercharge_sixths"]]
    b = [F(i,3) for i in BASE["three_times_baryon_charge"]]
    delta = [[bi/3-int(name in pair) for bi,name in zip(b,labels)]
             for pair in INPUT["flavour_pairs"]]
    r = [F(name == INPUT["slow_species"]) for name in labels]
    all_charges = [y,*delta,r]
    v = list(map(F,INPUT["fast_sphaleron_displacement"]))
    z = list(map(F,INPUT["disjoint_correlated_displacement"]))
    assert [dot(v,x) for x in all_charges] == [0]*5
    assert [dot(z,x) for x in all_charges] == [0,0,0,0,1]
    assert dot(b,v) == dot(b,z) == 3 and all(vi*zi==0 for vi,zi in zip(v,z))
    norm_sq = [sum(a*a/wi for a,wi in zip(row,w)) for row in [v,z]]
    assert norm_sq == [6,8]
    # Duality on the other six species: independently assign five projections,
    # even while leaving all single-species variances at their ideal values.
    indices = [labels.index(i) for i in ("u","e_R","mu_R","tau_R","H")]
    sub = [[row[i] for i in indices] for row in all_charges]
    for j in range(5):
        target = [F(k==j) for k in range(5)]
        vector = solve(sub,target)
        assert [dot(row,vector) for row in sub] == target

    d = list(map(F,BASE["slow_example_delta_e_mu_tau_and_R"][:3]))
    affinity = F(OLD["zero_total_delta_example"]["A_initial"])
    c0 = F(BASE["one_Higgs_three_generations_fast_limit"])
    k0 = F(OLD["B_minus_Beq_over_tagged_log_odds"])
    eps = list(map(F,INPUT["residual_projection_abs_error"]))
    snapshots = {}
    baseline = None
    for e in map(F, INPUT["competitor_epsilons"]):
        k = [[(w[i] if i==j else 0)+e*(v[i]*z[j]+z[i]*v[j])
              for j in range(dim)] for i in range(dim)]
        diag = diagonal_proof(k)
        assert [row[i] for i,row in enumerate(k)] == w
        grams = [[covariance(k,x,y1) for y1 in all_charges] for x in all_charges]
        if baseline is None:
            baseline = grams
        assert grams == baseline
        def neutral(x,y1):
            return covariance(k,x,y1)-covariance(k,x,y)*covariance(k,y,y1)/grams[0][0]
        D = [[neutral(x,y1) for y1 in delta] for x in delta]
        g = [neutral(x,r) for x in delta]
        h = [neutral(b,x) for x in delta]
        c = solve(D,h)
        coeff = neutral(b,r)-dot(c,g)
        alpha = solve(D,[n-p*affinity for n,p in zip(d,g)])
        predicted = dot(c,d)+coeff*affinity
        assert predicted == dot(h,alpha)+neutral(b,r)*affinity
        residual = [bi-c0*sum(i) for bi,i in zip(b,zip(*delta))]
        residual_proj = [neutral(residual,x) for x in [*delta,r]]
        assert residual_proj == [0,0,0,k0+3*e] and c == [c0]*3
        rr = neutral(r,r)-dot(g,solve(D,g))
        assert 6/rr == F(BASE["reference_inverse_susceptibility_T2"])
        if e == 0:
            assert predicted == F(OLD["zero_total_delta_example"]["B_initial"])
        snapshots[str(e)] = {
            "equilibrium_B_coefficients": fmt(c), "fixed_flavours_B_over_affinity": str(coeff),
            "neutral_residual_row": fmt(residual_proj), "fixed_flavours_R_over_affinity": str(rr),
            "LDL_positive_minimum": str(min(diag)), "heldout_B":str(predicted),
            "heldout_B_decimal": round(float(predicted),12)}
    radius = dot(eps,list(map(abs,alpha))+[abs(affinity)])
    return {"neutral_flavour_gram": [fmt(row) for row in D], "neutral_flavour_R":fmt(g),
            "left_right_squared_norms_in_ideal_metric": fmt(norm_sq),
            "ideal_positive_moment_domain_eps_squared_less_than": "1/48",
            "comparison_models": snapshots, "heldout_deltas":fmt(d),"heldout_affinity":str(affinity),
            "heldout_flavour_chemical_coordinates":fmt(alpha),
            "error_rectangle_B_radius":str(radius),"error_rectangle_B_decimal":round(float(radius),12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    blob = (json.dumps(run(),indent=2)+"\n").encode()
    path = HERE / "results.json"
    if args.check:
        if path.read_bytes()!=blob:
            raise SystemExit("2262 results have changed")
    else:
        path.write_bytes(blob)
    print("2262",sha256(blob).hexdigest()[:12])
