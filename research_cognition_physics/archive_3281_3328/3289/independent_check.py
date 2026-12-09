"""Full finite-N thermal support spectrum, adiabatic and isothermal compliances."""
import argparse
import json
from math import isclose, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def thermal(ring, beta):
    e,u = np.linalg.eigh(ring)
    weights = np.exp(-beta*(e-e[0]))
    return e,u,weights/sum(weights)


def susceptibility(e,u,p,operator,beta):
    rotated = u.T @ operator @ u
    diag = rotated.diagonal()
    mean = p @ diag
    i,j = np.triu_indices(len(e),1)
    gap = e[j]-e[i]
    # A degenerate multiplet would have to be diagonalized in the probe there.
    significant = p[i] > 1e-14
    assert min(gap[significant]) > 1e-10
    weights = 2*p[i]*(-np.expm1(-beta*gap))*rotated[i,j]**2
    offres = sum(weights/gap)
    populations = beta*(p @ (diag-mean)**2)
    return mean, offres, populations, gap, weights


def solve(h0, bond, force, f0, beta, cfg, count, extra):
    mass, spring = cfg["support_mass"],cfg["bare_spring_constant"]
    omega = sqrt(spring/mass)
    x = np.diag(np.sqrt(np.arange(1,count)/(2*mass*omega)),1)
    x += x.T.copy()
    ident = np.eye(count)
    coordinate = np.kron(x,np.eye(4))
    ring_force = np.kron(ident,force)
    bare = np.kron(np.diag(omega*(np.arange(count)+0.5)),np.eye(4))
    h = bare+np.kron(ident,h0)+np.kron(x,f0*np.eye(4)-force)
    if extra:
        grid,s = np.linalg.eigh(x)
        h -= extra*np.kron((s*(1-np.cos(grid))) @ s.T,bond)
    e,u,p = thermal(h,beta)
    average, isolated, diag, gaps, weights = susceptibility(e,u,p,coordinate,beta)
    isothermal = isolated+diag
    var = p @ np.sum((coordinate @ u)**2,axis=0)-average**2
    eps = cfg["constant_load_test_step"]
    def logz(load):
        vals = np.linalg.eigvalsh(h-load*coordinate)
        return -beta*vals[0]+np.log(sum(np.exp(-beta*(vals-vals[0]))))
    chi_fd = (logz(eps)-2*logz(0.)+logz(-eps))/(beta*eps**2)
    assert abs(chi_fd-isothermal) < 2e-5
    if extra == 0:
        favg, foff, fdiag, _, _ = susceptibility(e,u,p,ring_force,beta)
        assert abs(favg-f0-spring*average)<2e-8
        assert abs(isothermal-1/spring-(foff+fdiag)/spring**2)<3e-6
    fsum = weights @ gaps
    assert abs(fsum-1/mass) < 5e-7
    return {
        "mean_position": float(average), "position_standard_deviation": float(sqrt(var)),
        "isothermal_static_compliance": float(isothermal),
        "isolated_retarded_zero_frequency_compliance": float(isolated),
        "diagonal_population_contribution": float(diag),
        "momentum_kick_to_mean_position": {
            str(t): float(weights @ np.sin(gaps*t)) for t in cfg["impulse_holdout_times"]},
        "coordinate_f_sum": float(fsum),
    }


def numbers(tree):
    for v in tree.values():
        if isinstance(v,dict):
            yield from numbers(v)
        else:
            yield v


def calculate():
    cfg = read("independent_inputs.json")
    assert cfg["ring_count"] == 1
    ring = read(cfg["clamped_ring"])
    forward = np.diag(ring["real_bonds"][:3],-1)
    forward[0,-1] = ring["real_bonds"][-1]
    h0 = np.diag(ring["onsite"])-forward-forward.T
    bond = np.zeros((4,4))
    bond[2,1]=bond[1,2]=1
    force = -ring["edge_slope"]*bond
    beta = ring["comparison_inverse_temperature"]
    e,u,p = thermal(h0,beta)
    f0,ret,diag,_,_ = susceptibility(e,u,p,force,beta)
    contact = p @ (u.T @ bond @ u).diagonal()
    records = {}
    for extra in cfg["bounded_nonlinear_bond_strengths"]:
        two = [solve(h0,bond,force,f0,beta,cfg,n,extra) for n in cfg["oscillator_basis_sizes"]]
        differences = [abs(a-b) for a,b in zip(numbers(two[0]),numbers(two[-1]))]
        assert max(differences)<8e-6
        records[str(extra)] = {
            "clamped_origin_isothermal_stiffness": cfg["bare_spring_constant"]-extra*contact-ret-diag,
            "clamped_origin_frozen_population_stiffness": cfg["bare_spring_constant"]-extra*contact-ret,
            "joint_equilibrium": two[-1]}
    return {"reference_ring_force": float(f0), "finite_single_ring_and_support": records}


def compatible(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compatible(v,b[k]) for k,v in a.items())
    return isclose(a,b,rel_tol=5e-7,abs_tol=1e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        assert compatible(result, read("independent_results.json"))
        print("3289 full thermal ring and moving support, compliance split and impulse sum verified")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
