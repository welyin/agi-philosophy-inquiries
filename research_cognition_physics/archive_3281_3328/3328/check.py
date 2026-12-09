"""Finite-wall ingoing scalar response, horizon heating and the KK threshold clock."""
import argparse
import cmath
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def horizon_series(w,z,order):
    iw=1j*w
    coeff=[1.+0j]
    for n in range(order):
        prev=coeff[n-1] if n else 0.
        coeff.append((((4*n+2)*iw-n*(n+1))*coeff[n]+2*iw*n*prev)/
                     ((n+1)*(n+1-2*iw)))
    value=sum(a*z**n for n,a in enumerate(coeff))
    deriv=sum(n*coeff[n]*z**(n-1) for n in range(1,len(coeff)))
    return value,deriv


def integrate(cfg,w,n):
    x=cfg["start_radius_over_rh"]
    wall=cfg["drive_wall_radius_over_rh"]
    q,p=horizon_series(w,x-1,cfg["ingoing_series_order"])
    step=(wall-x)/n
    def rhs(x,q,p):
        return p,(2j*w*x*q-(2*x-1-2j*w*x*x)*p)/(x*(x-1))
    max_error=0.
    for _ in range(n):
        a,b=rhs(x,q,p)
        c,d=rhs(x+step/2,q+step*a/2,p+step*b/2)
        e,f=rhs(x+step/2,q+step*c/2,p+step*d/2)
        g,h=rhs(x+step,q+step*e,p+step*f)
        q+=step*(a+2*c+2*e+g)/6
        p+=step*(b+2*d+2*f+h)/6
        x+=step
        flux=x*x*(abs(q)**2-(1-1/x)*(p*q.conjugate()).imag/w)
        max_error=max(max_error,abs(flux-1))
    T=1/q
    # Flux/current uses the coordinate frequency, not the wall observer's proper frequency.
    delta_phi_over_m4=math.sqrt(1.5)*cfg["fractional_KK_threshold_amplitude"]
    dm_over_m=math.pi*w*delta_phi_over_m4**2*abs(T)**2
    assert max_error<3e-7
    return {"omega_rh":w,"proper_wall_frequency_times_rh":w/math.sqrt(1-1/wall),
            "transfer_horizon_over_wall_real_imag":[T.real,T.imag],
            "transfer_phase_on_same_advanced_time_radians":cmath.phase(T),
            "absorbed_power_over_area_times_wall_phi_dot_squared_average":abs(T)**2,
            "delta_M_over_M_per_cycle":dm_over_m,"delta_S_over_S_per_cycle":2*dm_over_m,
            "largest_horizon_normalized_Killing_flux_error":max_error}


def compute(cfg):
    wall=cfg["drive_wall_radius_over_rh"]
    outer=cfg["echo_outer_radius_over_rh"]
    modes=[]
    for w in cfg["drive_frequencies_omega_rh"]:
        rows=[integrate(cfg,w,n) for n in cfg["radial_mesh_intervals"]]
        tr=[complex(*r["transfer_horizon_over_wall_real_imag"]) for r in rows]
        assert abs(tr[0]-tr[1])<5e-8
        modes.append(rows[-1])
    tinyw=1e-5
    static_limit=integrate(cfg,tinyw,cfg["radial_mesh_intervals"][-1])
    small_t=complex(*static_limit["transfer_horizon_over_wall_real_imag"])
    phase_coefficient=wall-1+math.log(wall)
    assert abs(small_t.imag/tinyw+phase_coefficient)<3e-7
    # In the slow drift, mu=d(phi_infty)/dt and phi=mu t-D/r+... .
    scale_drift=cfg["small_drift_rh_dlog_KK_dt"]
    normalized_mu=-math.sqrt(1.5)*scale_drift
    echo=2*math.sqrt(1-1/wall)*((outer-wall)+math.log((outer-1)/(wall-1)))
    sizes=cfg["scale_hierarchy_in_string_lengths"]
    assert 1<sizes["R"]<sizes["zero_KK_beam_wavelength"]<sizes["shell_thickness"]<sizes["horizon_radius"]
    fixed_entropy=[]
    for u in [-.07,.09]:
        volume=math.exp(6*u)
        rho=1/math.sqrt(volume)
        energy_10d=volume*rho
        fixed_entropy.append({"u":u,"internal_volume_ratio":volume,"ten_dimensional_horizon_radius_ratio":rho,
                              "entropy_ratio":volume*rho**2,"ten_dimensional_energy_ratio":energy_10d,
                              "four_dimensional_energy_ratio":math.exp(-3*u)*energy_10d})
        assert abs(fixed_entropy[-1]["four_dimensional_energy_ratio"]-1)<2e-14
    # Spherical ingoing flux with m(v)/M=3s^2-2s^3 during the shell.
    radius=.8
    lo,hi=0.,1.
    for _ in range(54):
        t=(lo+hi)/2
        if t*t*(3-2*t)<radius:
            lo=t
        else:
            hi=t
    shell={"areal_radius_over_final_rh":radius,"arrival_fraction_at_zero_outgoing_expansion":(lo+hi)/2,
           "outgoing_expansion_times_rh_before":1/radius,"outgoing_expansion_times_rh_after":(1-1/radius)/radius,
           "ingoing_expansion_times_rh":-2/radius}
    return {"wall_echo_proper_time_over_rh":echo,"finite_frequency":modes,
            "low_frequency_imaginary_transfer_over_omega_rh":small_t.imag/tinyw,
            "analytic_phase_coefficient_with_minus_sign":-phase_coefficient,
            "drift":{"canonical_mu_rh_over_M4":normalized_mu,"D_over_M4_rh":normalized_mu,
                     "inflow_power_over_M4_squared":4*math.pi*normalized_mu**2,
                     "fractional_mass_increase_per_rh":normalized_mu**2,
                     "fractional_entropy_increase_per_rh":2*normalized_mu**2},
            "fixed_entropy_modulus_sweep":fixed_entropy,"infalling_zero_mode_source":shell,
            "leading_static_soft_coefficients_H_B_C_after_light_light_divide_by_four":[.5,1.,1.]}


def matches(a,b):
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in b)
    if isinstance(b,list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=4e-8,abs_tol=1e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    out=HERE/"results.json"
    data=compute(cfg)
    if parser.parse_args().check:
        assert matches(data,json.loads(out.read_text(encoding="utf-8")))
    else:
        out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS: future-horizon scalar, causal boundary condition, conserved flux and area heating")
