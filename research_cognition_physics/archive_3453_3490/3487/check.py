"""Mechanical work and clock-inferred stress, computed from the same two-mass lattice."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
MATCH = json.loads((HERE / INPUT["matched_material"]).read_text(encoding="utf-8"))[-1]["root"]
THETA = MATCH["angle"]
A, B = 2*math.cos(THETA), -2*math.sin(THETA)
D = MATCH["internal_ratio"] * (math.cos(THETA)+math.sin(THETA))
MASSES = sorted(np.linalg.eigvalsh(np.diag([D]*3,1)+np.diag([D]*3,-1))[-2:])
L = INPUT["sites_per_axis"]
Q = 2*math.pi*INPUT["clock_probe_mode_index"]/L


def harmonics(k, first, third):
    return first*np.sin(k) + third*np.sin(3*k)


def band(k, mass, gamma, u):
    signs = np.array([1.,-1.,0.])
    extension = np.expm1(signs*u)
    values = harmonics(k, A*np.exp(-gamma[0]*extension), B*np.exp(-gamma[1]*extension))
    return float(math.sqrt(mass*mass+values@values))


def clock_momentum(k):
    center = harmonics(k,A,B)
    plus = harmonics(k+Q,A,B)
    minus = harmonics(k-Q,A,B)
    return ((center+plus)**2-(center+minus)**2)/(8*Q)


def support(gamma):
    grid = 2*math.pi*np.arange(L)/L
    f = harmonics(grid,A,B)
    kap = harmonics(grid,A*gamma[0],B*gamma[1])
    tau = harmonics(grid,A*gamma[0]*(gamma[0]-1),B*gamma[1]*(gamma[1]-1))
    x, y, z = np.ix_(f,f,f)
    kx, ky = kap[:,None,None], kap[None,:,None]
    tx, ty = tau[:,None,None], tau[None,:,None]
    first = -x*kx + y*ky
    second = kx*kx + x*tx + ky*ky + y*ty
    sea_curvature = 0.
    blank_origin = 0.
    for mass in MASSES:
        en = np.sqrt(mass**2+x*x+y*y+z*z)
        blank_origin += float(np.mean(first/en))
        sea_curvature -= float(np.mean(second/en-first**2/en**3))
    assert abs(blank_origin)<1e-13
    total = INPUT["elastic_stiffness_per_original_site"]+sea_curvature
    assert total>0
    return {"sea_generalized_force_per_site_at_origin":blank_origin,
            "sea_energy_curvature_per_site":sea_curvature,
            "stiffness_per_site_including_elastic_support":total}


def mode(k, mass, gamma, stiffness):
    fx,fy,_ = harmonics(k,A,B)
    kap = harmonics(k,A*gamma[0],B*gamma[1])
    vvertex = A*np.cos(k)+3*B*np.cos(3*k)
    energy = band(k,mass,gamma,0.)
    mechanical = float((fx*kap[0]-fy*kap[1])/energy)
    kinematic = float((k[0]*fx*vvertex[0]-k[1]*fy*vvertex[1])/energy)
    rate = clock_momentum(k)
    finite_clock = float((k[0]*rate[0]-k[1]*rate[1])/energy)
    step = INPUT["differentiation_step"]
    difference = (band(k,mass,gamma,-step)-band(k,mass,gamma,step))/(2*step)
    assert abs(difference-mechanical)<2e-8
    return {"mass":float(mass),"particle_energy":energy,"tag_generalized_force_on_handle":mechanical,
            "static_band_differentiation_force":difference,"kinematic_stress":kinematic,
            "finite_q_clock_stress":finite_clock,
            "tag_force_minus_kinematic_stress":mechanical-kinematic,
            "equilibrium_handle_shift_leading_one_extra_particle":mechanical/(L**3*stiffness),
            "external_tag_work_at_negative_and_positive_strain":[
                band(k,mass,gamma,u)-energy for u in INPUT["finite_log_strains"]]}


def run():
    common = (A+3*B)/(A+9*B)
    second = np.linalg.solve([[A,3*B],[A,27*B]],[A+3*B,3*(A+27*B)])
    assert np.allclose(second,[.75-6.75*B/A,3.25+A/(12*B)])
    settings = {"single_decay_length":(common,3*common),"two_calibrated_lengths":second}
    devices = {}
    for label,gamma in settings.items():
        g1,g3 = gamma
        coefficients = [((A*g1+3**power*B*g3)-power*(A+3**power*B)) *
                        (-1)**((power-1)//2)/math.factorial(power) for power in (1,3,5)]
        assert abs(coefficients[0])<2e-15
        if label=="two_calibrated_lengths":
            assert abs(coefficients[1])<2e-15
            assert abs(coefficients[2]-2*(A-27*B)/15)<3e-15
        spring = support(gamma)
        checks = []
        for idx in INPUT["holdout_index_xyz"]:
            k = 2*math.pi*np.array(idx)/L
            lines = [mode(k,m,gamma,spring["stiffness_per_site_including_elastic_support"])
                     for m in MASSES]
            assert abs(lines[0]["tag_generalized_force_on_handle"]*lines[0]["particle_energy"]
                       -lines[1]["tag_generalized_force_on_handle"]*lines[1]["particle_energy"])<2e-14
            if idx==[14,9,0]:
                for line in lines:
                    assert line["tag_generalized_force_on_handle"]>0
                    assert line["finite_q_clock_stress"]<0 and line["kinematic_stress"]<0
            checks.append({"registered_index":idx,"momenta":k.tolist(),"light_and_heavy":lines})
        devices[label]={"gamma_1":float(g1),"gamma_3":float(g3),
                        "decay_lengths_in_original_spacings":[1/g1,3/g3],
                        "Taylor_kappa_minus_k_fprime_orders_1_3_5":coefficients,
                        "support":spring,"tests":checks}
    kx,ky=2*math.pi*np.array([14,9])/L
    fx,fy=harmonics(np.array([kx,ky]),A,B)
    per_gamma=[float(A*(fx*math.sin(kx)-fy*math.sin(ky))),
               float(B*(fx*math.sin(3*kx)-fy*math.sin(3*ky)))]
    metric=float(kx*fx*(A*math.cos(kx)+3*B*math.cos(3*kx))
                 -ky*fy*(A*math.cos(ky)+3*B*math.cos(3*ky)))
    assert min(per_gamma)>0 and metric<0
    return {"theta":THETA,"first_signed_harmonic":A,"third_signed_harmonic":B,
            "masses":list(MASSES),"q":Q,"original_sites":L**3,
            "sea_particle_count":2*L**3,"oblique_force_numerator_per_gamma1_gamma3":per_gamma,
            "oblique_kinematic_numerator":metric,"devices":devices}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)):
        return math.isclose(a,b,rel_tol=5e-9,abs_tol=7e-10)
    return a==b


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    computed=run()
    output=HERE/"results.json"
    if cli.parse_args().check:
        assert close(computed,json.loads(output.read_text(encoding="utf-8")))
        print("3487 registered strain, force, and support check passed")
    else:
        output.write_text(json.dumps(computed,indent=2)+"\n",encoding="utf-8")
