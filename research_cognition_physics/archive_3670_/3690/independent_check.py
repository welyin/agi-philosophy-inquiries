"""Uniform all-direction bounds and a transverse sine-coordinate shell check."""
import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
M = json.loads((HERE/CFG["matter"]).read_bytes())["reference_electron_mass_MeV"]
ALPHA = json.loads((HERE/CFG["charge"]).read_bytes())["fine_structure"]
SPEC = importlib.util.spec_from_file_location("actual_links", HERE.parent/"3680/independent_check.py")
LINK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LINK)


def bounds():
    qmin, qmax = CFG["momentum_MeV"]
    bmin, bmax = CFG["bandwidth_MeV"]
    low_k, high_k = CFG["cubic_coefficient"]
    tl, th = CFG["slow_longitudinal_fraction"]
    yl, yh = CFG["transverse_radius_in_units_q_squared_over_B"]
    h = qmax/bmin
    mu = M*bmax/qmin**2
    slow = math.hypot(th, yh*h)
    fast = math.hypot(1-tl, yh*h)
    slow_e_max = math.hypot(slow, M/qmin)
    fast_e_min = (1-th)*(1-h*h*fast**2/24)
    slow_e_min = tl*(1-h*h*slow**2/24)
    inner = ((mu**2+yl**2)/(2*tl*(1-tl))
             -(1-th)**3/72*(1-h*h*fast**2/30) + high_k)
    outer = ((yh**2-slow**4/12)/(slow_e_max+th)
             -fast**4/(12*(1-th+fast_e_min)) + low_k)
    jac_low = (yl-h*slow**3/6)/slow_e_max-h*fast**3/(6*fast_e_min)
    jac_high = (1+h*slow**3/(6*yl))/slow_e_min+(1+h*fast**3/(6*yl))/fast_e_min
    min_vertex2 = float(np.sinc(h/(2*np.pi))**2)
    width = ALPHA*(th-tl)*min_vertex2*M*M/(jac_high*slow_e_max**2*qmax)
    path = CFG["hbar_c_MeV_m"]/width
    depth = CFG["beam_length_m"]/path
    assert inner < 0 < outer and jac_low > 0 and depth>math.log(100.)
    # Cone extension: keep the spin mass term and radial Jacobian correlated.
    fast_e_max = math.hypot(fast,M/qmin)
    frac = h*(slow**3+fast**3*slow_e_max/fast_e_min)/(6*yl)
    joint = ALPHA*(th-tl)*min_vertex2*M*M*(1/slow_e_max+1/fast_e_max)/((1+frac)*qmax)
    weak = json.loads((HERE/CFG["weak_window"]).read_bytes())
    s = weak["outgoing_charge_momentum_MeV"]
    d_hi = (1+s/qmin)**3/72+M*M*bmax**2/(2*s*(1-s*s/(72*bmin*bmin))*qmin**3)
    largest_axis_loss = (1-th)*math.cos(math.pi/18)-yl*h
    cone_inner = ((mu*mu+yl*yl)/(2*tl*(1-tl))+d_hi
                  -largest_axis_loss**4*(1-h*h*fast**2/30)/(24*(1-tl)))
    mean_velocity = 1+d_hi*qmin**3/(bmin**2*(qmax-qmin))
    mean_survival = mean_velocity*CFG["hbar_c_MeV_m"]/(math.e*CFG["beam_length_m"]*joint)
    assert cone_inner<0 and 0<mean_survival<.01
    return {"upper_inner_energy_excess_in_qh2":inner, "lower_outer_energy_excess_in_qh2":outer,
            "minimum_radial_derivative_over_h":jac_low, "maximum_q_times_derivative_over_r":jac_high,
            "maximum_slow_E_over_q":slow_e_max,"minimum_vertex_norm_squared":min_vertex2,
            "tree_width_lower_MeV":width, "decay_length_upper_m":path,
            "original_survival_upper":math.exp(-depth),
            "minimum_fraction_of_rate_for_registered_maximum_survival":
                -math.log(CFG["minimum_survival_to_resolve"])/depth,
            "joint_mass_gradient_width_lower_MeV":joint,"cone_upper_effective_cubic":d_hi,
            "upper_cone_inner_defect_over_qh2":cone_inner,"cone_mean_velocity_upper":mean_velocity,
            "cone_uniform_q_mean_survival_upper":mean_survival}


def direct_test():
    qs = CFG["momentum_MeV"]
    bs = CFG["bandwidth_MeV"]
    ks = CFG["cubic_coefficient"]
    ts = CFG["slow_longitudinal_fraction"]
    yl, yh = CFG["transverse_radius_in_units_q_squared_over_B"]
    values = []
    axis_errors = []
    for raw, q, b, kappa, t in itertools.product(
            ((1,0,0),(1,1,1),(-2,3,5)), qs, bs, ks, ts):
        n = np.array(raw)/np.linalg.norm(raw)
        a = np.cross(n,np.eye(3)[np.argmin(abs(n))])
        a /= np.linalg.norm(a)
        c = np.cross(n,a)
        omega = q*(1-kappa*(q/b)**2)
        for phi in (0.,.63):
            v = a*np.cos(phi)+c*np.sin(phi)
            def pair(r):
                return (1-t)*q*n+r*v, -t*q*n+r*v
            def excess(r):
                p,l = pair(r)
                return LINK.energy(M,b,p)+LINK.energy(M,b,l)-omega
            lo, hi = yl*q*q/b, yh*q*q/b
            assert excess(lo)<0<excess(hi)
            for _ in range(52):
                r = (lo+hi)/2
                if excess(r)<0:
                    lo = r
                else:
                    hi = r
            r = (lo+hi)/2
            p,l = pair(r)
            # A direct matrix evaluation of both polarization eigenvalues.
            e1,u1 = np.linalg.eigh(LINK.hamiltonian(M,b,p))
            e2,u2 = np.linalg.eigh(LINK.hamiltonian(M,b,l))
            pos = u1[:,e1>0]
            neg = u2[:,e2<0]
            mats = [pos.conj().T@LINK.vertex(b,l,(q*n,e))@neg for e in (a,c)]
            pol = np.array([[np.vdot(x,y) for y in mats] for x in mats])
            jac = np.dot(v,b*np.sin(p/b))/e1[-1]+np.dot(v,b*np.sin(l/b))/(-e2[0])
            emin = np.linalg.eigvalsh(pol)[0]
            assert emin>=np.sinc(q/(2*b*np.pi))**2*M**2/(e2[0]**2)
            assert abs(pol.imag).max()<1e-12
            values.append((r,emin,q*jac/r))
            if raw==(1,0,0):
                af = LINK.energy(M,b,(1-t)*q*n)
                ass = LINK.energy(M,b,t*q*n)
                rho2 = ((omega-af-ass)*(omega+af+ass)*
                        (omega-af+ass)*(omega+af-ass)/(4*omega**2))
                assert rho2>0
                transverse = 2*b*np.sin(p[1:]/(2*b))
                axis_errors.append(abs(float(transverse@transverse)/rho2-1))
    data = np.array(values)
    assert max(axis_errors)<2e-8
    return {"cases":len(values),"axis_Kallen_relative_error":max(axis_errors),
            "smallest_polarization_gram_eigenvalue":float(data[:,1].min()),
            "largest_q_times_derivative_over_r":float(data[:,2].max()),
            "sampled_radius_range_MeV":[float(data[:,0].min()),float(data[:,0].max())]}


def compare(new,old,key=None):
    if isinstance(new,dict):
        assert new.keys()==old.keys()
        for name in new:
            compare(new[name],old[name],name)
    else:
        np.testing.assert_allclose(new,old,rtol=2e-7,
                                   atol=6e-9 if key=="axis_Kallen_relative_error" else 0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data={"all_directions":bounds(),"direct_matrix_spot_checks":direct_test()}
    if args.check:
        compare(data,json.loads((HERE/"independent_results.json").read_bytes()))
        print("3690 shell, polarization, lifetime and axis sine-coordinate checks passed")
    else:
        print(json.dumps(data,indent=2,allow_nan=False))
