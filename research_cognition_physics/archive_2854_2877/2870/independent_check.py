"""Two copies, all local swaps, and low-mode cosine expectation without a Gaussian closure."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def read(f): return json.loads((HERE/f).read_text(encoding="utf8"))

def variance_test():
    # Exact 6-site mask enumeration for two standing-wave eigenvalues and their partners.
    n=6
    eigen=np.array([0.5,0.6,1.7,2.3,1.7,0.6])
    basis=np.fft.fft(np.eye(n),axis=0)/math.sqrt(n)
    matrix=(basis.conj().T @ np.diag(eigen) @ basis).real
    vals=np.array([np.array(s)@matrix@np.array(s)/n for s in itertools.product((-1,1),repeat=n)])
    assert abs(vals.mean()-eigen.mean())<1e-13
    exact=2*np.var(eigen)/n
    assert abs(np.var(vals)-exact)<1e-13
    mean=np.mean(np.exp(-vals/2))
    jensen=math.exp(-eigen.mean()/2)
    assert jensen<=mean<=jensen+exact/8
    return float(mean)

def checked():
    cfg=read("../2865/inputs.json")
    a=cfg["initial_spacing_times_mass"]
    rect=read("../2857/inputs.json")["rectangles_in_inverse_higgs_mass"]["narrow"]
    dims=[round(L/a) for L in rect+[cfg["normal_length_in_inverse_mass"]]]
    assert dims==[8,512,64]
    ind=np.meshgrid(*(np.arange(n) for n in dims),sparse=True,indexing="ij")
    waves=[2*np.sin(np.pi*i/n)/a for n,i in zip(dims,ind)]
    w=np.sqrt(1+sum(k*k for k in waves))
    high=(ind[2]>=16)&(ind[2]<=48)
    n=int(w.size)
    u=.3
    x=(1+.25*high)/(2*w)
    p=(1+.25*high)*w/2
    c=.375*high
    assert np.max(abs(x*p-c*c-.25))<1e-14
    # Initial pressure using the full canonical stress, not equipartition assumed for all Gaussians.
    def stress(pos,mom):
        kin=np.mean(mom)/(2*a**3)
        mass=np.mean(pos)/(2*a**3)
        grad=np.array([np.mean(k*k*pos)/(2*a**3) for k in waves])
        return float(kin+mass+grad.sum()),kin-mass-grad.sum()+2*grad
    rho,press=stress(x,p)
    # Equipartition test on a second, non-vacuum reflection-balanced number preparation.
    occ=high*(1+(ind[0]==0))
    sx=(occ+.5)/w
    sp=(occ+.5)*w
    rr,pp=stress(sx,sp)
    # Use an explicit uniform average over the full three-dimensional frequency count.
    disparity_derivative=4*float(np.mean(np.broadcast_to((waves[2]**2-waves[0]**2)*c,dims)))/a**3
    assert abs(np.mean(sp)-a**3*rr)<1e-11
    assert abs(np.mean(sx)-a**3*(rr-pp.sum()))<1e-11
    # Conditional variance for each independent local swap mask. Its eigenvalues are real in position basis.
    results={}
    for sig in (-1,1):
        lam=x+u*u*p+2*sig*u*c
        assert lam.min()>0
        jensen=math.exp(-lam.mean()/2)
        variance=2*np.var(lam)/n
        results[str(sig)]=[float(jensen)-1e-13,float(jensen+variance/8)+1e-13]
    gap=[results["-1"][0]-results["1"][1],results["-1"][1]-results["1"][0]]
    assert .0878<gap[0]<gap[1]<.0880
    init=math.exp(-(1+u*u)/4)
    return {"cells":n,"fraction_high":float(np.mean(high)),
            "both_initial_energy_density_over_m4":rho,"two_copy_free_pressure_derivative_difference":disparity_derivative, "both_initial_pressures_over_m4":press.tolist(),
            "anti_mixed_zero_mode_separation":float(2*c.mean()),"initial_cosine_both":init,
            "cosine_expectation_intervals":results,"guaranteed_contrast_interval":gap,
            "comparison_number_state_direct_site_Q":float(sx.mean()),"comparison_number_state_direct_site_P":float(sp.mean()),
            "six_cell_mask_enumeration_cosine":variance_test()}

def agree(x,y):
    if isinstance(x,dict): return x.keys()==y.keys() and all(agree(v,y[k]) for k,v in x.items())
    if isinstance(x,list): return len(x)==len(y) and all(agree(v,w) for v,w in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-12,abs_tol=5e-14)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    z=checked()
    if args.check: assert agree(z,read("independent_results.json"))
    else: (HERE/"independent_results.json").write_text(json.dumps(z,indent=2)+"\n",encoding="utf8")
    print(z["guaranteed_contrast_interval"])
