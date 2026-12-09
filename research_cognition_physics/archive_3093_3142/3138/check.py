"""Which coherent source is visible at an isolated pole of exchangeable copies?"""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def test_core_rotation(energies, a, g, delta):
    r = len(energies)
    matrices = []
    residues = []
    for strengths in ([1,0], [math.sqrt(.8),math.sqrt(.2)],
                      [math.sqrt(.8),-math.sqrt(.2)]):
        links = np.kron(strengths,g*a)
        L = np.diag(np.append(np.tile(energies,2),g*g*np.sum(a*a/energies)+delta))
        L[:-1,-1] = L[-1,:-1] = -links
        values, vec = np.linalg.eigh(L)
        # All pole and core resolvent readings, including arbitrarily weak spectral lines.
        z = np.array([sum(vec[-1]**2/(values+x)) for x in (.02,.4,1.7)])
        matrices.append((values,z))
        v = np.array([a @ vec[i*r:(i+1)*r,0] for i in range(2)])
        residues.append(np.outer(v,v))
    for values,z in matrices[1:]:
        assert np.allclose(values,matrices[0][0])
        assert np.allclose(z,matrices[0][1])
    u = np.ones(2)/np.sqrt(2)
    s = residues[0][0,0]
    return [float(u@r@u/s) for r in residues],s


def solve(cfg):
    # Every copy is present in every experiment, with the same dynamics before feedback.
    e = np.array(cfg["precursor_squared_masses"])
    a = np.array(cfg["each_port_wave_packet"])
    g = cfg["gain"]
    for delta in (0.,.3,1.):
        factors,rr = test_core_rotation(e,a,g,delta)
        assert np.allclose(factors,[.5,.9,.1])
    factors,rr = test_core_rotation(e,a,g,0.)
    n=3
    common = np.ones(n)/np.sqrt(n)
    p0 = np.outer(common,common)
    J = cfg["intercopy_stiffness"]
    L0 = np.kron(np.eye(n),np.diag(e)) + np.kron(J*(np.eye(n)-p0),np.eye(len(e)))
    source = np.kron(np.eye(n),a)
    links = g*source.T @ common
    core = links @ np.linalg.solve(L0,links)
    L = np.diag(np.append(np.zeros(n*len(e)),core))
    L[:-1,:-1]=L0
    L[:-1,-1]=L[-1,:-1]=-links
    values,vectors=np.linalg.eigh(L)
    assert abs(values[0])<1e-13 and values[1]>.5
    v = source@vectors[:-1,0]
    assert np.allclose(np.outer(v,v),rr*p0)

    perturbed = np.array(cfg["perturbed_port_weights"])
    perturbed /= np.linalg.norm(perturbed)
    R = np.outer(perturbed,perturbed) + cfg["background_floor"]*np.eye(n)
    def permuted(perm):
        return R[np.ix_(perm,perm)]
    matrices=[permuted(p) for p in itertools.permutations(range(n))]
    average = sum(matrices)/len(matrices)
    defect=max(np.linalg.norm(permuted(p)-R,2) for p in ([1,0,2],[0,2,1]))
    eps=1.5*defect
    assert np.linalg.norm(R-average,2)<=eps+1e-13
    vals=np.linalg.eigvalsh(R)
    r,cont=vals[-1],vals[-2]
    sine_bound=eps/(r-cont-eps)
    sine=np.linalg.norm((np.eye(n)-p0)@perturbed)
    upper=min(r, cont+(r-cont)*sine_bound**2)
    actual=float(np.linalg.eigvalsh((np.eye(n)-p0)@R@(np.eye(n)-p0))[-1])
    assert sine<=sine_bound and actual<=upper
    return {"two_port_common_intensity_rel_to_one":
            factors, "single_port_reference_absolute_residue":rr,
            "three_source_diagonal_pole":float(v[0]**2),
            "generator_op_norm_defect":defect,"largest_eigenvalue":r,
            "second_eigenvalue":cont,"upper_bound_any_dark_input":upper,
            "maximum_actual_dark_intensity":actual,
            "actual_common_intensity":float(common@R@common),
            "lower_bound_common_intensity":r*(1-sine_bound**2)}


def tidy(x):
    return {k:([float(format(v,".9g")) for v in val] if isinstance(val,list)
               else float(format(val,".9g"))) for k,val in x.items()}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    answer=tidy(solve(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    if args.check:
        assert answer == json.loads((HERE/"results.json").read_text(encoding="utf8"))
        print("3138 main OK")
    else:
        print(json.dumps(answer,indent=2))
