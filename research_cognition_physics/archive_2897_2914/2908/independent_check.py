"""Real adjoint seam transport on a periodic square and Higgs-reduced matter indices."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def basis():
    entries = [np.diag([1,-1,0])/math.sqrt(2),np.diag([1,1,-2])/math.sqrt(6)]
    for a,b in itertools.combinations(range(3),2):
        w = np.zeros((3,3),complex)
        w[a,b] = 1/math.sqrt(2)
        entries.extend([w+w.conj().T,1j*(w-w.conj().T)])
    return np.array(entries)


def adjoint(u, generators):
    images = np.array([u @ t @ u.conj().T for t in generators])
    coefficients = np.einsum("aij,bji->ab",generators,images)
    assert np.max(abs(coefficients.imag)) < 1e-14
    result = coefficients.real
    np.testing.assert_allclose(result.T @ result,np.eye(8),atol=1e-14)
    return result


def kinetic(n, a, b):
    mat = np.zeros((8*n*n,8*n*n))
    eye = np.eye(8)
    def block(x,y):
        j = 8*(x*n+y)
        return slice(j,j+8)
    for x,y in itertools.product(range(n),repeat=2):
        i = block(x,y)
        for target,transport in [(block((x+1)%n,y),a if x==n-1 else eye),
                                 (block(x,(y+1)%n),b if y==n-1 else eye)]:
            mat[i,i] += eye
            mat[target,target] += eye
            mat[i,target] -= transport
            mat[target,i] -= transport.T
    return np.linalg.eigvalsh(n*n*mat)


def compute():
    cfg = read("inputs.json")
    sectors = read(cfg["flux_receipts"])["orders_to_allowed_flux_at_receipts"]
    assert sectors["6"]==[1] and sum(map(len,sectors.values()))==1
    g = basis()
    center = np.exp(2j*math.pi/3)
    p = np.diag([1.,center,center**2])
    q = np.roll(np.eye(3),1,axis=0)
    np.testing.assert_allclose(p@q,center*q@p,atol=2e-15)
    a,b = adjoint(p,g),adjoint(q,g)
    np.testing.assert_allclose(a@b,b@a,atol=1e-14)
    eye = np.eye(8)
    shifted = np.linalg.svd(np.vstack([a-eye,b-eye]),compute_uv=False)
    assert min(shifted)>1
    fixed = adjoint(np.diag([np.exp(1j*.7),1,1]),g)-eye
    split_dimension = 8-np.linalg.matrix_rank(fixed,tol=1e-12)
    assert split_dimension==4
    scale = (math.tau/3)**2
    cuts = cfg["spectral_cuts_in_lowest_twisted_squared_units"]
    widths = cfg["spectral_resolution_same_units"]
    numbers = []
    for n in [4,6]:
        eigs = kinetic(n,a,b)/scale
        periodic = kinetic(n,eye,eye)/scale
        first = (n*math.sin(math.pi/(3*n))/(math.pi/3))**2
        np.testing.assert_allclose(eigs[:4],first,atol=5e-13)
        np.testing.assert_allclose(eigs[4:8],2*first,atol=5e-13)
        counts=[int(sum(eigs<cut)) for cut in cuts]
        original=[int(sum(periodic<cut)) for cut in cuts]
        assert counts==[0,4] and original==[8,8]
        assert all(min(abs(eigs-cut))>widths for cut in cuts)
        numbers.append({"sites_per_axis":n,"first_in_continuum_gap_units":float(eigs[0]),
                        "second_in_continuum_gap_units":float(eigs[4]),
                        "twisted_window_counts":counts,"periodic_window_counts":original})
    # The split representative realizes c1(E_d)=-1 and c1(E_u)=+2.
    examples = {}
    for k in cfg["common_generation_twist_examples"]:
        down = np.array([-1,0,0])+k
        up = down+1
        result = [int(sum(up)),int(sum(down)),k-1,k]
        assert result==[3*k+2,3*k-1,k-1,k] and result[:2]!=[9,9]
        examples[str(k)] = result
    return {"commuting_adjoint_holonomy_min_nonzero_singular":float(min(shifted)),
            "split_n1_parallel_real_color_generators":int(split_dimension),
            "square_laplacian":numbers,"direct_sum_index_examples_u_d_e_nu":examples}


def check(d,r):
    if isinstance(d,dict):
        assert d.keys()==r.keys()
        for k in d:
            check(d[k],r[k])
    elif isinstance(d,list) and d and isinstance(d[0],dict):
        assert len(d)==len(r)
        for x,y in zip(d,r):
            check(x,y)
    else:
        np.testing.assert_allclose(d,r,rtol=2e-11,atol=3e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=compute()
    if parser.parse_args().check:
        check(result,read("independent_results.json"))
        print("2908 real lattice holonomies, low colour modes and generation indices checked")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
