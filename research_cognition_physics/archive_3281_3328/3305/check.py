"""One determinant for the original two real species: fixed-charge contact and fusion."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
prior = json.loads((HERE/CFG["bound_profiles"]).read_bytes())
helpers = runpy.run_path(str(HERE/CFG["profile_routines"]))
ball,profile = helpers["ball"],helpers["profile"]


def density_check():
    eta = np.diag([1.,-1.,-1.,-1.])
    grad = np.array([[.3,.6,-.2,.1],[-.4,.2,.3,.7]])
    S = grad.T@grad
    s = np.trace(eta@S)
    W = .62
    L0 = s/2-W
    T = S-eta*L0
    Ttrace = np.trace(eta@T)
    direct = W**2-W*s/2+s**2/8-np.trace(eta@S@eta@S)/4
    stress = -(np.trace(eta@T@eta@T)-Ttrace**2/2)/4
    np.testing.assert_allclose(direct,stress)
    # +/- probes of the original determinant verify its local second Taylor coefficient.
    eps = .0002
    def raw(z):
        return np.sqrt(-np.linalg.det(eta+z*S))/(1+z*W)
    fd = (raw(eps)+raw(-eps)-2)/(2*eps**2)
    np.testing.assert_allclose(fd,direct,rtol=2e-7)
    return {"local_contact_from_raw_determinant":fd,"from_invariants":direct,
            "from_conserved_stress":stress}


def sample(w):
    info = ball(w)
    k,R,_,_,_ = info
    z,weights = leggauss(CFG["radial_gauss_order"])
    rr,measure = [],[]
    for a,b in [(0,R),(R,R+CFG["tail_lengths"]/k)]:
        r = (a+b)/2+(b-a)*z/2
        rr.extend(r)
        measure.extend(4*np.pi*r*r*weights*(b-a)/2)
    f,grad = profile(np.asarray(rr),w,info)
    return f,grad,np.asarray(measure)


def state(data):
    w = data["omega"]
    f,grad,dr = sample(w)
    A,B,W = (w*f)**2,grad**2,np.minimum(f*f,1.)
    E0 = dr@(A+B+W)
    Q0 = dr@(2*w*f**2)
    np.testing.assert_allclose([E0,Q0],[data["total_energy"],data["charge"]],rtol=2e-13)
    pieces = [-dr@(W**2),dr@(W*(A-B)),.5*dr@((A+B)**2)]
    slope = sum(pieces)
    deltaQ = dr@(-2*w*f*f*(W+A+B))
    # An optional replacement of the bare potential, invisible to both the vacuum and the smaller ball.
    threshold = CFG["alternative_threshold_amplitude"]
    info = ball(w)
    extra_slope = 0.
    if w*info[2] > threshold:
        lo,hi = 0.,info[1]
        for _ in range(56):
            mid = (lo+hi)/2
            if profile(np.array([mid]),w,info)[0][0]>threshold:
                lo = mid
            else:
                hi = mid
        u,wt = leggauss(CFG["radial_gauss_order"])
        r = hi*(1+u)/2
        flocal = profile(r,w,info)[0]
        extra_slope = (4*np.pi*r*r*wt*hi/2)@np.exp(-1/(flocal**2-threshold**2))
    # Local Hamiltonian at the same true canonical momentum. Rationalized near vacuum/tail.
    def canonical(lam):
        den = (1+lam*W)**2
        positive_root = np.sqrt((1-2*lam*B)/den-2*lam*A)
        H = (2*A+(2*W+2*B+lam*W*W)/den)/(1+positive_root)
        # Determine true angular velocity from j=2*w*f², then check the original determinant charge.
        new_w = w/positive_root
        sign = np.sqrt((1-2*lam*B)/(1+2*lam*new_w**2*f*f))
        local_q = 2*new_w*f*f*sign/(1+lam*W)
        np.testing.assert_allclose(local_q,2*w*f*f,rtol=2e-14)
        return dr@H
    # With frozen angular velocity instead, the actual Noether charge already changes at O(lambda).
    eps = 1e-5
    def exact_Q_same_w(lam):
        return dr@(2*w*f*f*np.sqrt((1-2*lam*B)/(1+2*lam*A))/(1+lam*W))
    np.testing.assert_allclose((exact_Q_same_w(eps)-exact_Q_same_w(-eps))/(2*eps),deltaQ,rtol=2e-8)
    fd = (canonical(eps)-canonical(-eps))/(2*eps)
    np.testing.assert_allclose(fd,slope,rtol=2e-8)
    samples = []
    for v in CFG["Vb_values"]:
        l = 1/v
        exact = canonical(l)
        samples.append({"Vb":v,"leading_plus_first_order_E":E0+l*slope,
                     "exact_initial_fixed_local_charge_energy":exact,
                     "initial_energy_beyond_linear":exact-E0-l*slope,
                     "Noether_charge_drift_if_frequency_held":exact_Q_same_w(l)-Q0})
    return {"Q":Q0,"omega":w,"E0":E0,"pieces_minus_W2_Wkin_grad4":pieces,
            "alternative_high_amplitude_potential_extra_energy_slope":extra_slope,
            "fixed_total_Q_stationary_slope":slope,
            "fixed_local_Q_frozen_profile_slope_central":fd,
            "fixed_profile_and_frequency_charge_slope":deltaQ,
            "wrong_energy_slope_if_frequency_and_profile_held":slope+w*deltaQ,
            "maximum_local_gradient_expansion_numerator_on_nodes":max(2*max(A),2*max(B),max(W)),
            "held_local_charge_samples":samples}


def compute():
    a,b = state(prior["one_initial_ball"]),state(prior["merged_ground_branch_profile"])
    release0 = 2*a["E0"]-b["E0"]
    slope = 2*a["fixed_total_Q_stationary_slope"]-b["fixed_total_Q_stationary_slope"]
    results = []
    for x,y in zip(a["held_local_charge_samples"],b["held_local_charge_samples"]):
        actual = 2*x["exact_initial_fixed_local_charge_energy"]-y["exact_initial_fixed_local_charge_energy"]
        pred = release0+slope/x["Vb"]
        results.append({"Vb":x["Vb"],"predicted_release_to_first_order":pred,
                       "frozen_charge_profiles_exact_endpoint_work":actual,
                       "exact_fixed_local_charge_minus_linear":actual-pred})
    return {"local_covariant_contact_check":density_check(),"Q_ball":a,"double_Q_ball":b,
            "contact_release":slope,"base_release":release0,
            "alternative_release_slope_after_same_single_ball_calibration":
                slope+2*a["alternative_high_amplitude_potential_extra_energy_slope"]
                     -b["alternative_high_amplitude_potential_extra_energy_slope"],
            "release_shift_per_single_ball_energy_shift":slope/a["fixed_total_Q_stationary_slope"],
            "frozen_state_energy_checks":results}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,atol=4e-8,rtol=4e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    output=compute()
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(output,json.loads(path.read_bytes()))
        print("3305 OK")
    else:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
