"""Retarded transfer and radiated power for two finite, current-continuous ports."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_bytes())


def ball(k_radius):
    # 3 j1(x)/x, evaluated by the convergent ball angular-moment series.
    term = 1.
    value = term
    for j in range(1,12):
        term *= -k_radius**2/(2*j*(2*j+3))
        value += term
    return value


def record(z):
    return [float(z.real),float(z.imag)]


def values(cfg, profile, r, z, omega):
    c = cfg["speed"]
    k = omega/c
    d = profile["dipole_endpoint_separation_d"]
    a = profile["endpoint_insulating_ball_radius"]
    C = profile["coulomb_energy_length_C"]
    q = cfg["peak_charge_amplitude"]
    f2 = ball(k*a)**2
    def outgoing(dz):
        radius = np.hypot(r,dz)
        return np.exp(1j*k*radius)/radius
    scalar = C*f2*(2*outgoing(z)-outgoing(z+d)-outgoing(z-d))
    n = cfg["line_midpoints_each_half"]
    u = (np.arange(2*n)+.5)*d/n-d
    line = d/n * np.sum((d-abs(u))*outgoing(z+u))
    vector = -C*f2*k*k*line
    kernel = scalar+vector
    m1 = k/r+1/r**2
    m2 = k*k/r+3*k/r**2+3/r**3
    kerr = C*k*k*d**3*(2*m1+d*m2)/(12*n**2)
    # Independent angular radiation integrals use direct angular patterns.
    scale = C*omega**4*q**2*d*d/(8*math.pi*c**3)
    nz = cfg["source_power_integral_panels"]
    uz = -1+(np.arange(nz)+.5)*2/nz
    pattern = (1-uz*uz)*np.sinc(k*d*uz/(2*math.pi))**2
    single = scale*2*math.pi*2/nz*sum(pattern)
    single_error = scale*2*math.pi*(2+4*k*d/2+7*(k*d/2)**2/6)/(3*nz**2)
    t, wt = np.polynomial.legendre.leggauss(64)
    phi = (np.arange(128)+.5)*2*math.pi/128
    phase = k*(z*t[:,None]+r*np.sqrt(1-t**2)[:,None]*np.cos(phi))
    pattern_nodes = (1-t**2)*np.sinc(k*d*t/(2*math.pi))**2
    single *= f2
    cross = scale*f2*2*math.pi*sum(wt*pattern_nodes*np.mean(np.cos(phase),axis=1))
    plus, minus = 2*(single+cross), 2*(single-cross)
    from_port = -2*omega*q*q*kernel.imag
    assert abs(plus-minus-from_port)<=2*omega*q*q*kerr+2e-13
    blind = (math.hypot(r,max(0,abs(z)-d))-2*a)/c
    tail = (math.hypot(r,abs(z)+d)+2*a)/c
    aperture = cfg["cone_radians"]
    shift = cfg["rigid_detour"]
    chord = 2*math.sin(aperture/2)
    central = 2*shift*abs(math.sin(k*d/2))
    length = d+2*shift
    radius = math.hypot(shift,d/2)
    amp_low = max(0., central-chord*(1+k*radius)*length)
    solid_angle = 2*math.pi*(1-math.cos(aperture))
    per_length_scale = scale*f2/d**2
    cone_straight_upper = per_length_scale*solid_angle*(d*math.sin(aperture))**2
    cone_detour_lower = per_length_scale*solid_angle*amp_low**2
    return dict(K=record(kernel),charge_term=record(scalar),current_term=record(vector),
                normalized_kernel_midpoint_error=kerr,
                signed_probe_quadratures=record(q*kernel),earliest_support_time=blind, latest_support_time=tail,
                source_single_power=single,single_midpoint_error=single_error,
                both_in_phase_power=plus,both_opposite_power=minus,difference_measured_angular=plus-minus,
                difference_from_mutual_kernel=from_port,cone_straight_upper=cone_straight_upper,
                cone_detour_lower=cone_detour_lower,detour_axial_per_steradian=per_length_scale*central**2)


def calculate(cfg):
    profile = read(cfg["fixture"]); old = read(cfg["old_fixture"])
    zero = read(cfg["static"])["zero_spacing"]
    omega0 = (cfg["hubbard_U"]+math.hypot(cfg["hubbard_U"],4*cfg["hubbard_hop"]))/2
    positions = {"end_to_end":(zero,1.),"center_to_leaf":(cfg["arm_r"],.5)}
    out = {}
    for name,(r,z) in positions.items():
        dc = values(cfg,profile,r,z,0)["K"][0]
        predicted_dc = 0. if name=="end_to_end" else old[str(cfg["arm_r"])]["arm_interaction"]
        assert abs(dc-predicted_dc)<1e-12
        rows = {}
        for key in cfg["frequencies"]:
            omega = omega0 if key=="odd_charge_transition" else float(key)
            row = values(cfg,profile,r,z,omega)
            start,end = cfg["drive_flat"]
            t0=cfg["finite_fourier_start"]; t1=t0+cfg["complete_cycles"]*2*math.pi/omega
            # Entire enclosing sphere and its interior have reached the steady cycle.
            d=profile["dipole_endpoint_separation_d"]
            enclosure = cfg["calorimeter_sphere_radius"]+math.hypot(r,z)/2+d/2+profile["endpoint_insulating_ball_radius"]
            assert t0-enclosure/cfg["speed"]>=start and t1<end
            row.update(omega=omega,acquisition_interval=[t0,t1])
            assert row["cone_detour_lower"]>row["cone_straight_upper"]
            q = cfg["peak_charge_amplitude"]
            half = (cfg["phase_meter_error_per_quadrature"]+cfg["geometry_plus_medium_transfer_error"]
                    +q*row["normalized_kernel_midpoint_error"])
            pradius = 2*(cfg["mean_total_power_error_per_drive"]+cfg["geometry_plus_medium_power_error_per_drive"])
            pradius += 2*omega*q*q*row["normalized_kernel_midpoint_error"]
            row.update(probe_halfwidth_each=half,power_difference_halfwidth=pradius)
            assert abs(row["signed_probe_quadratures"][1])>half
            assert row["difference_from_mutual_kernel"]>pradius
            rows[key]=row
        out[name] = dict(dc=dc,frequencies=rows)
    return out


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k,v in a.items():
            compare(v,b[k])
    else:
        np.testing.assert_allclose(a,b,atol=2e-12,rtol=2e-10)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    flags=arg.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write",action="store_true")
    flags.add_argument("--check",action="store_true")
    opts=arg.parse_args()
    output=calculate(read("inputs.json"))
    if opts.write:
        (HERE/"results.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
    else:
        compare(output,read("results.json"))
        print("2976 DC re-use, conserved finite-ball retardation, finite-window power and path counterexample checked.")

