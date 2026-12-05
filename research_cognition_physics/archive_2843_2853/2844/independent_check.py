"""Independent rectangular inner bound, outer lapse integration, and packet receipts."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_bytes())


def check():
    conf=read("inputs.json")
    bound=read(conf["wall_parameters"])
    gate=read(conf["operational_transfer"])["refitted_material_faster_gate"]["four_port_gate_time_s"]
    k=bound["wall_inverse_length_eV"]
    sec=6.582119569e-16/k
    x=conf["handoff_comoving_x"]
    Cmax=max(conf["nominal_core_compactness"])+conf["core_compactness_error"]
    echo_and_gate=2*conf["mirror_radius_fraction"]*(1+conf["mirror_relative_error"])
    echo_and_gate+=(gate+conf["extra_central_launch_delay_s"])/sec
    # A slightly coarser algebraic enclosure, without solving Kepler's equation.
    smax=echo_and_gate+x/math.sqrt(1-Cmax*x*x)
    trial_angle=.73
    assert (trial_angle+math.sin(trial_angle))/(2*math.sqrt(Cmax))>smax
    amin=(1+math.cos(trial_angle))/2
    safe=x*amin
    ingress=(conf["scalar_first_support_over_core"]-x)*amin
    assert ingress>smax
    d=conf["collector_areal_radius_over_core"]
    node,weight=leggauss(160)

    def radial_integral(R,D,mu):
        r=(R+D)/2+(D-R)*node/2
        return float((D-R)/2*np.dot(weight,1/(1-mu/r)))

    def lapse_profile(mu):
        # Smooth positive density, maximal positive radial pressure on the slice.
        z=(node+1)/2
        m0=mu/4
        r=safe/(1-z)
        m=mu-(mu-m0)*(1-z)**2
        integral=np.dot(weight,(mu-m0)*(1-z)/(r-m))
        return float((1-m0/safe)*math.exp(-integral))

    rows=[]
    high_allowance=conf["robustness_example_added_external_2GM_over_Rc"]
    for nominal in conf["nominal_core_compactness"]:
        cap=(nominal+conf["core_compactness_error"])*conf["dust_taper_mass_ratio"]
        cap+=conf["total_external_compactness_allowance"]
        for extra in (0.,high_allowance):
            mu=cap+extra
            assert safe>mu and lapse_profile(mu)>=1-mu/safe
            polar_in=smax/(1-mu/safe)
            integral=radial_integral(safe,d,mu)
            exact=d-safe+mu*math.log((d-mu)/(safe-mu))
            assert abs(integral-exact)<1.e-10
            central=(polar_in+integral)*sec
            assert central<conf["receiver_run_proper_s"]
            wall=[5+s*math.log(3)/2 for s in (-1,1)]
            wall_latest=max(radial_integral(r,d,mu)*sec+
                            conf["wall_read_and_launch_proper_time_s"]/(1-mu/r) for r in wall)
            assert wall_latest<central
            g=(mu/(2*d**2)+d*conf["receiver_pressure_bound_4piG_Rc2_abs_p"])/math.sqrt(1-mu/d)
            fuel=conf["receiver_dry_mass_kg"]*math.expm1(g*conf["receiver_run_proper_s"]/sec)
            rows.append(dict(C=nominal,extra=extra,mu=mu,minimum_excess_radius=safe-mu,
                             central_latest_s=central,latest_wall_s=wall_latest,fuel_kg=fuel,
                             smooth_profile_radial_speed=lapse_profile(mu),universal_speed_floor=1-mu/safe))
    f=conf["conditional_link_efficiency"]*conf["collector_aperture_m2"]/(4*math.pi*(d*sec*299792458.)**2)
    n=conf["independent_emission_quanta_per_bit"]
    assert conf["bit_slot_duration_s"]*conf["bits_per_receipt"] < conf["extra_central_launch_delay_s"]
    count=conf["bits_per_receipt"]*conf["receipt_count"]
    p=count*math.exp(n*math.log1p(-f))
    energy=count*n*conf["local_emission_energy_eV_per_quantum"]*1.602176634e-19
    assert p<1.e-12 and count==96
    # Smooth, thin positive-density counterexample: local maximum of mass gradient
    # can be arbitrarily large at fixed added mass. sin^2 profile has unit mean/2.
    xs=8.5; thickness=1.e-10; shellmass=1.e-4
    dq=2*shellmass/thickness/xs**2-3*(.3742+shellmass)/xs**3
    assert dq>2000 and 1-dq*.05**2/4<0 and xs*.99>8
    return dict(outer_bound_rows=rows,protected_inner_time=smax,candidate_inner_minimum_a=amin,
                safe_radius=safe,first_external_influence_lower=ingress,
                packet_energy_joule=energy,detector_solid_angle_efficiency_per_quantum=f,
                probability_any_of_96_words_bits_missing_bound=p,shell_x_qprime_lower=dq)


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-11,abs_tol=1e-24)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=check()
    if args.write:
        with (HERE/"independent_results.json").open("x",encoding="utf8") as stream:
            stream.write(json.dumps(out,indent=2)+"\n")
    if args.check or not args.write:
        assert equal(out,read("independent_results.json"))
    print(json.dumps(out,indent=2))
