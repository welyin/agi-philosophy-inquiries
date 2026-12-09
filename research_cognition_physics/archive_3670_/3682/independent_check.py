"""Independent shell, matrix, angular normalization and blackbody checks."""
import argparse
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("peierls_links", HERE.parent/"3680/independent_check.py")
LINK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LINK)


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def polarizations(q):
    d = q/np.linalg.norm(q)
    u = np.cross(d, np.eye(3)[np.argmin(abs(d))])
    u /= np.linalg.norm(u)
    return [u, np.cross(d,u)]


def certify(b, low, high, radial, angle):
    a = math.sqrt((high-low)**2+2*high**2*(1+angle))/2
    p = radial[1]+a
    v = p+high
    jac = 2*(radial[0]-a-p**3/(6*b*b))/math.hypot(1,p)
    err_e = p**4/(24*b*b)
    shift = 2*err_e/jac
    def err_h(t):
        return t**2/(2*b)+t**3/(6*b*b)+shift
    ext_e = err_e+shift
    dproj = (err_h(p)+ext_e)/2
    zabs = max(high-1,math.hypot(1,p)-low)
    g = 1/(1-zabs)
    dg = g*g*(err_h(v)+ext_e)
    # Each midpoint of a bond is inside the ball of radius v (line
    # segment between two external/intermediate endpoints).
    dv = v/b+(v*v/2+high*high/24)/b**2
    damp = 2*(dg+2*g*dv)+1/b
    projected_rms_error = 2*(damp+4*g*dproj)
    assert jac>.18 and 2*math.sqrt(1+radial[0]**2+a*a)<2*low
    assert 2*math.hypot(1,radial[1])-2*err_e>2*high
    return dict(bandwidth_over_mass=b,half_K_upper=a,radial_derivative_lower=jac,
                radius_shift_upper=shift,projector_error_upper=dproj,
                propagator_error_upper=dg,single_vertex_error_upper=dv,
                lattice_rms_error_upper=projected_rms_error,
                certified_rms_lower=1/high-projected_rms_error)


def matrix_cases(b):
    dirs = np.array([[2.,-1.,3.],[-3.,4.,-1.]])
    dirs /= np.linalg.norm(dirs,axis=1)[:,None]
    values=[]
    for i,(w1,w2,cosine,orientation,n_idx) in enumerate(itertools.product(
            [1.2,1.3],[1.2,1.3],[-1.,-.9],[0,1],[0,1])):
        d, n = dirs[orientation], dirs[n_idx]
        e1=polarizations(d)[1]
        q1=w1*d
        q2=w2*(cosine*d+math.sqrt(1-cosine**2)*e1)
        r,k=LINK.outgoing(1.,b,[q1,q2],n)
        S=0
        for u,v in itertools.product(polarizations(q1),polarizations(q2)):
            a,c=LINK.blocks(1.,b,k,q1,q2,u,v)
            S+=np.linalg.norm(a+c)**2/8
        assert .45<r<1 and S>.6**2
        values.append(math.sqrt(S))
    return dict(cases=len(values),min_rms=min(values),max_rms=max(values))


def thermal(masses,clock,cfg):
    lo,hi=cfg["photon_energies_in_mass_units"]
    u0,u1=cfg["incoming_cosine_range"]
    r0=cfg["radial_bracket_mass_units"][0]
    rms=cfg["amplitude_norm_lower_in_inverse_mass_units"]
    Tmin,Tmax=clock["temperature_window_MeV"]
    alpha=clock["fine_structure"]
    z=cfg["occupation_test"]
    # Golden-rule final density per solid angle times e^4/(4 w1 w2).
    sigv=4*math.pi*alpha**2*r0**2*rms**2/(2*hi**2)
    raw=[]
    for m in masses:
        n = ((hi*m)**3-(lo*m)**3)/(3*math.pi**2*math.expm1(hi*m/Tmin))
        raw.append(n*n*(u1-u0)/4*sigv/m**2)
    H=math.sqrt(8*math.pi**3*clock["rho_effective_dof_upper"]/90)*Tmax**2/clock["planck_mass_unreduced_MeV"]
    cap=math.pi*Tmax**3/4
    net=min(raw)*(1-z)/(1+z)
    dt=cap/(net-3*H*cap)
    K=min(raw)/(2*cap)
    plateau=K/(K+3*H)
    dt99=-math.log1p(-.99/plateau)/(K+3*H)
    assert dt*H<cfg["deviation_budget_H_dt"] and plateau>.99
    return dict(sigv_times_mass2=sigv,empty_event_rate_lower=raw,
                upper_duration_seconds=dt*clock["hbar_MeV_s"],H_duration=H*dt,
                mixed_shape_duration_seconds=dt99*clock["hbar_MeV_s"])


def calculate():
    cfg=read(HERE/"inputs.json")
    spectrum=read(HERE/cfg["spectrum_input"])
    clock=read(HERE/cfg["thermal_clock_input"])
    masses=[r*spectrum["reference_electron_mass_MeV"] for r in spectrum["relative_masses"]]
    b=spectrum["minimum_hopping_MeV"]/max(masses)
    interval=certify(b,*cfg["photon_energies_in_mass_units"],cfg["radial_bracket_mass_units"],
                     max(cfg["incoming_cosine_range"]))
    assert interval["certified_rms_lower"]>cfg["amplitude_norm_lower_in_inverse_mass_units"]
    return dict(analytic_interval=interval,endpoint_matrix_checks=matrix_cases(b),
                kinetic_bounds=thermal(masses,clock,cfg))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    out=calculate()
    if parser.parse_args().check:
        assert LINK.close(out,read(HERE/"independent_results.json"))
        print("3682 independent lab-shell, Peierls matrix and thermal normalization passed")
    else:
        print(json.dumps(out,indent=2,allow_nan=False))

