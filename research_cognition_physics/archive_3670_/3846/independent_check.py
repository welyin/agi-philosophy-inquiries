"""Two bosons on open alternating lattices. Symmetric amplitudes in first quantization."""
from pathlib import Path
import argparse
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
I = json.loads((ROOT / "independent_inputs.json").read_text(encoding="utf-8"))


def remainder(x, n):
    return x**n / math.factorial(n)


def delta(U, J):
    return U/2+2*J**2/U


def propagate(radius, U, J, gradient_hz, validate=False):
    sites = np.arange(-radius,radius+1)
    eps = (sites%2)*delta(U,J) + sites*gradient_hz
    diagonal = eps[:,None]+eps
    diagonal.flat[::len(sites)+1] += U
    # Global energy shift improves Taylor convergence without changing measurements.
    center = (diagonal.max()+diagonal.min())/2
    diag = diagonal-center
    def apply(v):
        w = diag*v
        w[:-1,:] -= J*v[1:,:]
        w[1:,:] -= J*v[:-1,:]
        w[:,:-1] -= J*v[:,1:]
        w[:,1:] -= J*v[:,:-1]
        return w
    p = np.zeros_like(diagonal,dtype=complex)
    p[radius,radius]=1
    initial=p.copy()
    steps,degree=I["steps"],I["taylor_degree"]
    scale=-2j*np.pi*I["time_s"]/steps
    maxstep=abs(scale)*(abs(diag).max()+4*J)
    local_err=remainder(maxstep,degree+1)
    prop_err=math.expm1(steps*math.log1p(local_err))
    for _ in range(steps):
        term=p.copy()
        total=p.copy()
        for n in range(1,degree+1):
            term=apply(term)*(scale/n)
            total+=term
        p=total
    assert np.allclose(p,p.T,atol=1e-12) and abs(np.linalg.norm(p)-1) < 1e-10
    if validate:
        eye=np.eye(len(sites)**2)
        h=np.stack([apply(row.reshape(p.shape)).ravel() for row in eye])
        vals,vecs=np.linalg.eigh(h)
        exact=vecs@(np.exp(-2j*np.pi*I["time_s"]*vals)*(vecs.T@initial.ravel()))
        assert np.linalg.norm(exact-p.ravel()) < 1e-11
    probs=abs(p)**2
    a,b=radius-1,radius+1
    p_out=float(probs[(np.abs(sites[:,None])>1) | (np.abs(sites[None,:])>1)].sum())
    ports = np.abs(sites)==2
    odd_port = (ports[:,None] | ports[None,:]) & (sites[:,None] != sites[None,:])
    return {"at_least_one_outside":p_out,
            "any_odd_at_first_two_external_ports":float(probs[odd_port].sum()),
            "mean_number_outside":2*float(probs[abs(sites)>1].sum()),
            "return_020":float(probs[radius,radius]),"split_101":float(probs[a,b]+probs[b,a]),
            "dipole_atom_sites":float(np.sum(probs*(sites[:,None]+sites))),
            "taylor_norm_error_bound":prop_err,
            "outer_window_cut_state_norm_bound":min(2., 2*remainder(2*np.pi*I["time_s"]*4*J,radius+1))}


def compute():
    U,J,D=I["onsite_Hz"],I["hopping_Hz"],I["gradient_Hz_per_site"]
    rows={str(r):propagate(r,U,J,D,validate=r<=2) for r in (1,2,3,6,I["large_radius"])}
    rev=propagate(I["large_radius"],U,J,-D)
    largest=rows[str(I["large_radius"])]
    assert abs(rev["dipole_atom_sites"]+largest["dipole_atom_sites"]) < 2e-12
    assert abs(rev["at_least_one_outside"]-largest["at_least_one_outside"]) < 2e-12
    eU,eJ=I["onsite_error_Hz"],I["hopping_error_Hz"]
    nU,nJ=I["grid_counts"]
    grid=[propagate(I["grid_radius"],u,j,D) for u in np.linspace(U-eU,U+eU,nU)
          for j in np.linspace(J-eJ,J+eJ,nJ)]
    max_du=eU/(nU-1)
    max_dj=eJ/(nJ-1)
    # Uniform derivative of the retuned stagger; 0<=d_delta/dU<=1/2 here.
    max_ddelta=.5*max_du+4*(J+eJ)/(U-eU)*max_dj
    # Subtract the scalar middle of each diagonal perturbation spectrum.
    bound_hz=4*max_dj+.5*max_du+max_ddelta
    param_bound=2*math.pi*I["time_s"]*bound_hz
    norm_error=param_bound+max(r["outer_window_cut_state_norm_bound"]+
                              r["taylor_norm_error_bound"] for r in grid)
    roots=[math.sqrt(r["at_least_one_outside"]) for r in grid]
    lo=max(0,min(roots)-norm_error)**2
    hi=min(1,max(roots)+norm_error)**2
    edge_lo=max(0,min(math.sqrt(r["any_odd_at_first_two_external_ports"]) for r in grid)-norm_error)**2
    assert 0<edge_lo<=lo
    assert lo>0
    return {"nominal_radii_in_sites":rows,
            "parameter_box":{"uniform_lower_p_outside":lo,"uniform_upper_p_outside":hi,
                             "max_distance_to_grid_in_state_norm":param_bound,
                             "tested_grid_min":min(roots)**2,"tested_grid_max":max(roots)**2,
                             "all_norm_errors_bound":norm_error},
            "two_adjacent_parity_ports":{"uniform_lower_p":edge_lo,
            "ideal_launches_for_95pct_nonempty_witness":math.ceil(math.log(.05)/math.log1p(-edge_lo))},
            "independent_launches_for_95pct_at_least_one_outside_event":
                math.ceil(math.log(.05)/math.log1p(-lo))}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    return math.isclose(a,b,abs_tol=2e-13,rel_tol=1e-10)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args=ap.parse_args()
    res=compute()
    out=ROOT/"independent_results.json"
    if args.check:
        assert close(res,json.loads(out.read_text(encoding="utf-8")))
    else:
        out.write_text(json.dumps(res,indent=2)+"\n",encoding="utf-8")
    print("3846 hard-wall comparison and uniform empty-chain leakage bound verified")
