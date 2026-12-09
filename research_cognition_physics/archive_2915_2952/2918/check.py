"""Finite shell-load difference for the archived two-branch material clock."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(file):
    return json.loads((HERE/file).read_bytes())


def run():
    cfg=read("inputs.json")
    clock=read(cfg["clock"])
    mu=clock["reduced_mass"]
    lo,hi=clock["omega"]
    gm=cfg["G"]*cfg["shell_mass"]
    thick=cfg["radial_fractional_half_thickness"]
    inv1=math.atanh(thick)/thick
    inv3=1/(1-thick**2)**2
    v2=1+thick**2/3
    r0,r1=cfg["radii"]
    size=cfg["relative_radius_wall"]
    core=cfg["gaussian_cutoff_start"]
    assert size/2+cfg["center_support_radius"]<r0*(1-thick)
    def spectral(t):
        # Rationalize sqrt(Omega^2+z)-Omega and cancel the linear trace analytically.
        coeffs=(1,1,-2)
        dE=[]
        deriv=[]
        for w in (lo,hi):
            dE.append(-sum((c*t)**2/(2*w*(math.sqrt(w*w+c*t)+w)**2) for c in coeffs)/2)
            deriv.append(sum(c/math.sqrt(w*w+c*t) for c in coeffs)/4)
        return dE[1]-dE[0],deriv[1]-deriv[0]
    def fields(r):
        return 1-gm*inv1/r,gm*inv3/(5*r**3)
    rows=[]
    for r in cfg["radii"]:
        n,t=fields(r)
        delta,deriv=spectral(t)
        quadratic=6*t*t*(1/lo**3-1/hi**3)/16
        force=3*n*t*deriv/r-gm*inv1*delta/r**2
        rows.append(dict(radius=r,N_newton=n,positive_tide_eigenvalue=t,
                         proper_differential_shift=delta, coordinate_clock_difference=n*delta,
                         leading_proper_shift=quadratic, model_differential_generalized_force=force,
                         quadratic_force_in_flat_time=6*quadratic/r))
    work=rows[0]["coordinate_clock_difference"]-rows[1]["coordinate_clock_difference"]
    # Independent integration of the quadratic-state expectation of the physical load.
    nodes,weights=np.polynomial.legendre.leggauss(24)
    direct=0.
    for node,weight in zip(nodes,weights):
        r=(r0+r1)/2+node*(r1-r0)/2
        n,t=fields(r)
        delta,_=spectral(t)
        ev=np.array([1.,1.,-2.])
        covariance=np.diag(1/(2*mu*np.sqrt(hi**2+t*ev))-1/(2*mu*np.sqrt(lo**2+t*ev)))
        tide_force=-n*mu/2*np.trace((-3*t/r)*np.diag(ev)@covariance)
        direct+=weight*(r1-r0)/2*(tide_force-gm*inv1*delta/r**2)
    assert math.isclose(direct,work,rel_tol=2.e-11)
    t0,t1=[row["positive_tide_eigenvalue"] for row in rows]
    wmin=math.sqrt(lo*lo-2*t0)
    tail=min(1.,6*math.exp(-mu*wmin*core**2/3))
    wall_shift=tail/(2*mu*(size-core)**2*(1-tail))
    # Gap of unrestricted anisotropic oscillator minus upper bound on confined ground.
    gap=wmin-wall_shift
    segments=cfg["reset_segments_equal_in_tide"]
    variation=mu*size**2*(t0-t1)
    ramp_excitation=variation**2/(gap*segments)
    # Admissible reset error used here is trace distance relative to the confined ground.
    # A separate mean excess energy budget covers thermodynamic bookkeeping.
    energy_error=cfg["reset_energy_error_per_segment"]
    reset_trace=math.sqrt(energy_error/gap)
    extra_reset_work=2*variation*reset_trace+segments*2*energy_error
    # Upper bound the two active ramp errors; isotropic shell has constant proper Hamiltonian.
    transport_error=2*ramp_excitation+4*extra_reset_work
    carrier_upper=clock["flat_carrier"]+0.001
    assert carrier_upper>clock["flat_carrier"]+clock["flat_carrier_error"]+max(
        abs(row["proper_differential_shift"]) for row in rows)
    lapse_error=2*carrier_upper*cfg["per_radius_difference_of_lapse_error"]
    # Curvature strength at the two endpoints is calibrated including R, radial and angular density.
    # Bound d(delta)/dt from the quadrature form after cancellation of 1/w at t=0.
    frac_t=cfg["relative_tide_strength_error"]+4*cfg["relative_R_error"]
    max_e=2*t0*(1+frac_t)
    deriv_bound=6*t0*(1+frac_t)/8*sum((w*w-max_e)**(-1.5) for w in (lo,hi))
    tide_error=deriv_bound*frac_t*(t0+t1)
    sigma_omega=clock["omega_error"]
    freq_error=0.
    for t in (t0,t1):
        for lower in (lo-sigma_omega,hi-sigma_omega):
            freq_error+=sigma_omega*18*t*t/(16*lower**4)*(1-2*t/lower**2)**(-2.5)
    total=(8*wall_shift+transport_error+lapse_error+tide_error+freq_error
           +cfg["four_setting_center_and_higher_gravity_energy_error"]
           +cfg["four_setting_support_and_control_bias"]+cfg["four_setting_work_meter_error"])
    assert total<work/5
    # Exact Newton monopole self-energy for spherical a=0 shell:
    # assemble dM = M dv/(2h), interior mass M(v-vmin)/(2h).
    central=1-thick
    self_coefficient=(2*thick-central*math.log((1+thick)/central))/(4*thick**2)
    background=gm*cfg["shell_mass"]*self_coefficient*(1/r0-1/r1)
    M0=4*mu
    monotonic_step_dR_max=(t0-t1)*r1/(3*t1*segments)
    max_speed=2*monotonic_step_dR_max/cfg["proper_ramp_duration_per_segment"]
    return dict(shell=dict(GM=gm,total_M=cfg["shell_mass"],inverse_first_radial_moment=inv1,
                           inverse_third_radial_moment=inv3,effective_radial_mass=cfg["shell_mass"]*v2,
                           max_weak_potential=gm*inv1/r0, inner_radius_min=r0*(1-thick)),
                endpoint_rows=rows,positive_recovered_work_difference=work,integrated_unconfined_load=direct,
                ordinary_flat_clock_redshift_work_two_layouts_same=clock["flat_carrier"]*gm*inv1*(1/r1-1/r0),
                cargo_rest_mass_work_scale=M0*gm*inv1*(1/r0-1/r1),
                isotropic_shell_self_energy_work_scale=background,
                allowed_relative_work_meter_bias_if_separate_subtractions=cfg["four_setting_work_meter_error"]/background,
                cutoff_tail_probability=tail, one_ground_endpoint_wall_energy_upper=wall_shift,
                segment_gap_lower=gap, one_active_setting_extra_work_upper=ramp_excitation,
                reset_and_excitation_difference_upper=transport_error,
                geometry_calibration_work_error=tide_error, redshift_subtraction_error=lapse_error,
                flat_frequency_calibration_work_error=freq_error,
                combined_work_halfwidth=total,max_speed_smooth_step=max_speed,
                maximum_radial_bulk_kinetic=.5*cfg["shell_mass"]*v2*max_speed**2)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1.e-10,abs_tol=1.e-60)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    if args.write:
        with (HERE/"results.json").open("x",encoding="utf8") as stream:
            stream.write(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if args.check or not args.write:
        assert same(result,read("results.json"))
    print("Shell work difference and conditional error bound:",result["positive_recovered_work_difference"],result["combined_work_halfwidth"])
