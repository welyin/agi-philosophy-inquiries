"""Independent Newton force check from actual shell elements and both clock constituents."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MU = 1e6
GM = 4e-5
RADII = (0.125, 0.1375, 0.15)
S0, S1 = 0.98, 1.02
R_WALL = 0.02
OMEGAS = (1., 1.5)


def leg(size,lo,hi):
    nodes, weights = np.polynomial.legendre.leggauss(size)
    return (hi-lo)*nodes/2+(hi+lo)/2, weights*(hi-lo)/2


def average_inverse_cube():
    return (S0**-2 - S1**-2)/(2*(S1-S0))


def setup():
    cos_theta, weights = leg(12,-1,1)
    phi=2*math.pi*(np.arange(24)+0.25)/24
    nz=np.repeat(cos_theta,len(phi))
    az=np.tile(phi,len(cos_theta))
    rings=np.sqrt(1-nz*nz)
    directions=np.column_stack((rings*np.cos(az),rings*np.sin(az),nz))
    sphere_weights=np.repeat(weights/(2*len(phi)),len(phi))
    shells,radial_weights=leg(6,S0,S1)
    gh,wr=np.polynomial.hermite.hermgauss(3)
    index=np.array(list(itertools.product(range(len(gh)),repeat=3)))
    normals=math.sqrt(2)*gh[index]
    normal_weights=np.prod(wr[index]/math.sqrt(math.pi),axis=1)
    return directions,sphere_weights,shells,radial_weights/(S1-S0),normals,normal_weights


def shell_force_integral(R,shape,omega,setup_data):
    directions,weights,radii,wr,normal_nodes,normal_weights=setup_data
    weights=weights*(1+shape*(3*directions[:,2]**2-1)/2)
    e=shape*GM*average_inverse_cube()/(5*R**3)*np.array([1.,1.,-2.])
    dressed=np.sqrt(omega**2+e)
    # One constituent is at x/2, the other at -x/2; the symmetric nodes integrate both.
    y=normal_nodes/np.sqrt(8*MU*dressed)
    result=0.
    for v,weight in zip(radii,wr):
        offset=y/(v*R)
        dot=offset@directions.T
        sq=np.einsum("ij,ij->i",offset,offset)
        log_factor=-1.5*np.log1p(sq[:,None]-2*dot)
        correction=np.expm1(log_factor)-dot*np.exp(log_factor)
        result -= 4*MU*GM/R**2*(weight/v)*float(normal_weights@correction@weights)
    return result


def shell_gap_and_force(R):
    e=GM*average_inverse_cube()/(5*R**3)*np.array([1.,1.,-2.])
    w0,w1=[np.sqrt(omega**2+e) for omega in OMEGAS]
    # Rationalized square roots preserve tiny changes in the carrier.
    gap=.5*np.sum(e*(1/(w1+OMEGAS[1])-1/(w0+OMEGAS[0])))
    force=3/(4*R)*np.sum(e*(1/w1-1/w0))
    return float(gap),float(force)


def wall_certificate():
    R=RADII[0]
    max_e=2*GM*average_inverse_cube()/(5*R**3)
    min_omega=math.sqrt(min(OMEGAS)**2-max_e)
    sigma2=1/(2*MU*min_omega)
    def radial(z):
        return math.sqrt(2/math.pi)*math.exp(-z*z/2)
    z_half=(R_WALL/2)/math.sqrt(sigma2)
    prob=math.erfc(z_half/math.sqrt(2))+z_half*radial(z_half)
    energy=(2/R_WALL)**2/(2*MU)*prob/(1-prob)
    z=R_WALL/math.sqrt(sigma2)
    moment=sigma2*(3*math.erfc(z/math.sqrt(2))+(z**3+3*z)*radial(z))
    coef=3*MU*max_e/(2*R)
    clamp_norm=coef*R_WALL**2
    force_error_per_state=2*clamp_norm*math.sqrt(energy/min_omega)+coef*moment
    return {"uniform_wall_energy_error_each":energy,"uniform_force_error_each":force_error_per_state,
            "four_gap_endpoint_work_error":8*energy,"fidelity_loss_each":energy/min_omega}


def calculate():
    setup_data=setup()
    directions,weights=setup_data[:2]
    unit=np.array([1.,-2.,3.])/math.sqrt(14)
    shape=1.
    weighted=weights*(1+shape*(3*directions[:,2]**2-1)/2)
    harmonic_integrals=[]
    for degree in range(11):
        coeff=np.zeros(degree+1)
        coeff[-1]=1.
        harmonic_integrals.append(float(weighted@np.polynomial.legendre.legval(directions@unit,coeff)))
    target=np.zeros(11)
    target[0]=1.
    target[2]=(3*unit[2]**2-1)/10
    np.testing.assert_allclose(harmonic_integrals,target,atol=3e-14,rtol=0)
    checks=[]
    for R in RADII:
        gaps,forces=shell_gap_and_force(R)
        per_shape=[np.array([shell_force_integral(R,a,s,setup_data) for s in OMEGAS]) for a in (0,1)]
        particle_force=float(np.diff(per_shape[1]-per_shape[0]).item())
        np.testing.assert_allclose(particle_force,forces,atol=3e-14,rtol=1e-10)
        checks.append({"R":R,"differential_frequency":gaps,"force_from_two_body_integral":particle_force,
                       "force_from_spectrum":forces})
    rs,ws=leg(12,RADII[0],RADII[-1])
    force_integral=float(sum(w*shell_gap_and_force(r)[1] for w,r in zip(ws,rs)))
    difference=checks[0]["differential_frequency"]-checks[-1]["differential_frequency"]
    np.testing.assert_allclose(force_integral,difference,atol=5e-16)
    monopole=np.log1p((S1-S0)/S0)/(S1-S0)
    red=lambda r:1-GM*monopole/r
    distant=0.
    for r,w in zip(rs,ws):
        delta,force=shell_gap_and_force(r)
        distant+=w*(red(r)*force-GM*monopole*delta/r**2)
    endpoint=red(RADII[0])*checks[0]["differential_frequency"]-red(RADII[-1])*checks[-1]["differential_frequency"]
    np.testing.assert_allclose(distant,endpoint,atol=5e-16)
    return {"shell_inverse_cubic_radius_factor":average_inverse_cube(),
            "angular_monopole_quadrupole":target[[0,2]].tolist(),
            "higher_multipole_residual":float(max(abs(np.array(harmonic_integrals)-target))),
            "force_and_frequency":checks,"work_by_material_on_expanding_source":force_integral,
            "frequency_from_two_endpoints":difference,"first_order_center_lapse_at_endpoints":[red(r) for r in RADII[::2]],
            "work_in_common_stationary_time":distant,"redshifted_energy_endpoint_difference":endpoint,
            "wall":wall_certificate()}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-16 if abs(a)>1e-35 else 1e-55)


if __name__=="__main__":
    opts=argparse.ArgumentParser()
    opts.add_argument("--check",action="store_true")
    result=calculate()
    if opts.parse_args().check:
        baseline=json.loads((HERE/"independent_results.json").read_text(encoding="utf8"))
        assert close(result,baseline)
        print("2918 source masses, Jacobi force integrals, bounded-domain energies and finite work verified")
    else:
        print(json.dumps(result,indent=2))
