"""Flux of the fitted real dipoles and a distinct two-valley contact response."""
import argparse
import hashlib
import json
import math
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")
MU0 = 4*math.pi*1e-7  # Sufficient at the precision of the source fit.
MU_B = 9.2740101e-24
E = 1.602176634e-19
H = 6.62607015e-34
KB = 1.380649e-23


def flux(m,z,R):
    return MU0*m*R**2/(2*(R**2+z**2)**1.5)


def source_check():
    z, pickup = 300e-9, 115e-9/2
    field_lo, field_hi = .1374,.1376
    moments = (2.2e5*MU_B,8.9e5*MU_B)
    phi_e = H/E
    extrema = []
    for m in moments:
        max_flux = MU0*m/(3*math.sqrt(3)*z)
        assert abs(flux(m,z,math.sqrt(2)*z)/max_flux-1)<1e-14
        for rho in (.1,.5,1,2,3,10):
            assert flux(m,z,rho*z) < max_flux
        extrema.append({"flip_magnetic_moment_Am2":m,
            "center_field_microtesla":1e6*MU0*m/(2*math.pi*z**3),
            "centered_single_pickup_flux_h_over_e":flux(m,z,pickup)/phi_e,
            "largest_single_aperture_flux_h_over_e":max_flux/phi_e,
            "external_field_Zeeman_scale_eV":[field_lo*m/E,field_hi*m/E]})
    area = 8e-6*4e-6
    combined = (extrema[0]["largest_single_aperture_flux_h_over_e"]+
                6*extrema[1]["largest_single_aperture_flux_h_over_e"])
    assert .010 < combined < .0101
    return {"fitted_flip_limits":extrema,"optimal_disk_radius_nm":math.sqrt(2)*z*1e9,
            "seven_flip_any_aperture_upper_h_over_e":combined,
            "uniform_field_increment_over_scanned_rectangle_h_over_e":
                (field_hi-field_lo)*area/phi_e,
            "external_field_increment_mT":1e3*(field_hi-field_lo),
            "one_h_over_e_per_whole_rectangle_mT":1e3*phi_e/area}


def trans(x, mass, mass_over_kT):
    if mass==0:
        return 1.
    square = mass**2*(1-(x/mass_over_kT)**2)
    w = math.sqrt(abs(square))
    if w<1e-6:
        sinc = 1+square/6
    else:
        sinc = (math.sinh(w) if square>0 else math.sin(w))/w
    return 1/(1+mass**2*sinc**2)


def contact(mass, intervals):
    temperature, bias, mass_over_kT = .1,10.,100.
    bound = 54.  # Dimensionless E/kT. Last integration mesh is halved below.
    g = heat = current = noise = 0.
    f = lambda x: 1/(1+math.exp(x))
    for i in range(intervals+1):
        x = bound*(2*i/intervals-1)
        weight = 1 if i in (0,intervals) else (4 if i%2 else 2)
        t = trans(x,mass,mass_over_kT)
        f0,fl,fr = f(x),f(x-bias/2),f(x+bias/2)
        g += weight*t*f0*(1-f0)
        heat += weight*x*x*t*f0*(1-f0)
        current += weight*t*(fl-fr)
        noise += weight*(t*(fl*(1-fl)+fr*(1-fr))+t*(1-t)*(fl-fr)**2)
    scale = 2*bound/(3*intervals)
    g,heat,current,noise = (v*scale for v in (g,heat,current,noise))
    excess = noise-2*g
    return {"center_transmission":trans(0.,mass,mass_over_kT),
            "linear_conductance_over_e2_h":g,
            "linear_electronic_thermal_conductance_W_K":KB**2*temperature/H*heat,
            "voltage_microvolt":1e6*bias*KB*temperature/E,
            "current_nA":1e9*E*KB*temperature/H*current,
            "one_sided_excess_noise_A2_Hz":2*E**2*KB*temperature/H*excess,
            "excess_Fano":excess/current}


def numerical():
    clean = contact(0.,4000)
    assert abs(clean["linear_conductance_over_e2_h"]-1)<1e-12
    assert abs(clean["excess_Fano"])<1e-12
    clean["excess_Fano"]=0.
    clean["one_sided_excess_noise_A2_Hz"]=0.
    mu = math.acosh(math.sqrt(2))
    fine = contact(mu,8000)
    coarse = contact(mu,4000)
    for key,value in fine.items():
        assert abs(value-coarse[key]) <= 1e-10*max(abs(value),1e-40)
    assert abs(fine["center_transmission"]-.5)<1e-13
    assert .399 < fine["excess_Fano"] < .401
    return {"real_magnetic_sample":source_check(),
            "conditional_graphene_link_design":{"temperature_K":.1,"M_over_kBT":100.,
            "eV_over_kBT":10.,"M_length_over_hbar_v":mu,"one_spin_no_other_ports":True,
            "open":clean,"valley_mixing":fine}}


def rounded(obj):
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return list(map(rounded,obj))
    return float(f"{obj:.10g}") if isinstance(obj,float) else obj


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(rounded(numerical()),indent=2)+"\n").encode()
    if args.check:
        if OUT.read_bytes()!=data:
            raise SystemExit("independent results differ")
    else:
        OUT.write_bytes(data)
    print("PASS "+hashlib.sha256(data).hexdigest()[:12])
