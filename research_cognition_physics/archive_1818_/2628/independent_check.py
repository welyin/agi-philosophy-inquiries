"""Independent one-copy partial-transpose test on two neutral end stations."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path

P, Q = 6/7, 1/7

def state(z, v):
    amplitudes = [P, sqrt(P*Q), sqrt(P*Q), Q]
    def element(i,j):
        factor = 1 if (i==3)==(j==3) else (z if i==3 else z.conjugate())
        return amplitudes[i]*amplitudes[j]*factor*v**((i^j).bit_count())
    return [[element(i,j) for j in range(4)] for i in range(4)]

def partial_transpose(rho):
    return [[rho[(i&2)+(j&1)][(j&2)+(i&1)] for j in range(4)] for i in range(4)]

def reduction(rho):
    return [[sum(rho[2*i+k][2*j+k] for k in range(2)) for j in range(2)] for i in range(2)]

def purity(rho):
    return sum(abs(x)**2 for row in rho for x in row)

def witness(rho):
    pt=partial_transpose(rho)
    g=[[pt[i][j]/sqrt(pt[i][i].real*pt[j][j].real) for j in range(3)] for i in range(3)]
    a,b,c=g[0][1],g[0][2],g[1][2]
    det=(1-abs(a)**2)*(1-abs(b)**2)-abs(c-a.conjugate()*b)**2
    return det.real

def product(r):
    return [[r[i//2][j//2]*r[i%2][j%2] for j in range(4)] for i in range(4)]

def rounded(a):
    return 0.0 if abs(a)<1e-11 else round(a,10)

def report(z,v):
    rho=state(complex(z),v)
    local=reduction(rho)
    rival=product(local)
    assert all(abs(reduction(rival)[i][j]-local[i][j])<1e-12 for i in range(2) for j in range(2))
    assert all(abs(rival[i][i]-rho[i][i])<1e-12 for i in range(4))
    w=witness(rho)
    assert abs(w-((1-v**2)**2-v**4*abs(1-z)**2))<1e-12
    assert witness(rival)>-1e-12
    return {"z":[z.real,z.imag],"v":v,"normalized_principal_determinant":rounded(w),
            "unnormalized_determinant":rounded(P**4*Q**2*w),
            "global_minus_local_purity":rounded(purity(rho)-purity(local)),
            "separable_same_marginals_determinant":rounded(witness(rival))}

def calculate():
    return {"weights":{"A": "6/7","B":"1/7"},
            "cases":[report(z,v) for z,v in [(1,1),(0,1),(-1,1),(.6+.8j,1),(0,.8),(0,.7),(-1,.6)]],
            "sufficient_local_visibility_z_zero":rounded(1/sqrt(2)),
            "sufficient_local_visibility_z_minus_one":rounded(1/sqrt(3)),
            "max_normalized_complex_error_for_ideal_z_zero":rounded((5-sqrt(17))/4)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opts=p.parse_args()
    out=(json.dumps(calculate(),indent=2,sort_keys=True)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if opts.check:
        if path.read_bytes()!=out:
            raise SystemExit("stored results differ")
    else:
        path.write_bytes(out)
    print(hashlib.sha256(out).hexdigest()[:12])

if __name__=="__main__":
    main()
