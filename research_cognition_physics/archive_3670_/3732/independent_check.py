"""Solar wind angular coverage versus a common solar-neutrino source coefficient."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def band_moment(center_deg, power):
    lo = math.sin(math.radians(center_deg - 5))
    hi = math.sin(math.radians(center_deg + 5))
    return (hi**(power+1) - lo**(power+1)) / ((power+1) * (hi-lo))


def global_moment(k):
    return 0 if k % 2 else 1 / (k+1)


def wind_rule():
    centers = (0, 50, 60)
    m2 = [band_moment(c, 2) for c in centers]
    m4 = [band_moment(c, 4) for c in centers]
    a, b = m2[1]-m2[0], m2[2]-m2[0]
    c, d = m4[1]-m4[0], m4[2]-m4[0]
    p, q = 1/3 - m2[0], 1/5 - m4[0]
    w50 = (p*d-b*q)/(a*d-b*c)
    w60 = (a*q-p*c)/(a*d-b*c)
    weights = [w60/2, w50/2, 1-w50-w60, w50/2, w60/2]
    bins = [-60, -50, 0, 50, 60]
    errors = [sum(w*band_moment(i,k) for w,i in zip(weights,bins)) - global_moment(k)
              for k in range(7)]
    assert min(weights) > 0
    assert max(map(abs, errors[:6])) < 1e-14 and abs(errors[6]) > .001
    return {"center_degrees": bins, "solid_angle_band_weights": weights,
            "moment_errors_powers_0_to_6": errors}


def null_integral(a, b):
    return 1/5 + ((a+b)**2+2*a*b)/3 + (a*b)**2


def transverse_null():
    # x = unit normal to both point-probe directions dotted with emission direction.
    # This symmetric profile is invariant under a reversal of the chosen normal.
    def moment(power):
        return 105/8*(global_moment(power+2)-2*global_moment(power+4)+global_moment(power+6))
    monopole = moment(0)
    dipole = moment(1)
    quadrupole = (3*moment(2)-monopole)/2
    assert math.isclose(monopole,1,abs_tol=1e-14)
    assert abs(dipole) < 1e-14 and abs(quadrupole) < 1e-14
    peak = (105/8)*(1/3)*(1-1/3)**2
    assert math.isclose(peak,35/18)
    return {"unit_sphere_integral_as_mean":monopole,"dipole":dipole,
            "quadrupole_Legendre_coefficient_before_normalization":quadrupole,"max_to_mean":peak}


def model(inputs):
    sc = inputs["scales"]
    scale_to_flux = 4*math.pi*sc["AU_m"]**2
    solar_mass = sc["GM_sun_m3_s2"]/sc["G_m3_kg_s2"]
    kg_s_per_unit = solar_mass*1e-14/sc["julian_year_s"]
    flux = sum(u*e*f for u,e,f in zip(inputs["units_cm2_s"],inputs["mean_MeV"],
                                      inputs["no_luminosity_constraint_eq3_6"]["central"]))
    power_m2 = flux*1e4*sc["MeV_J"]
    nu_mass = scale_to_flux*power_m2/sc["c_m_s"]**2
    shifted_flux = nu_mass / scale_to_flux
    # Representative illustrative trajectories, not extracted spacecraft positions.
    cases = {}
    for a,b in [(0,0),(.1,-.6),(-.1,.8),(.13,-.95)]:
        norm = null_integral(a,b)
        def h(x):
            return ((x-a)*(x-b))**2/norm
        quadrature = sum(w*h(x) for x,w in ((-math.sqrt(3/5),5/18),(0,4/9),(math.sqrt(3/5),5/18)))
        peak = max(h(x) for x in (-1,1,a,b,(a+b)/2))
        assert abs(quadrature-1)<3e-14 and h(a)==h(b)==0 and peak <= 9+1e-12
        cases[f"{a},{b}"] = {"normalized_integral": quadrature,"profile_peak_to_mean":peak}
    v0 = -10.2
    nu = nu_mass/kg_s_per_unit
    photon = 6.76
    # Both examples fit the exact central composite rate with g fixed at zero.
    inward = .5
    base_wind = inward-photon-nu-v0
    w_if_nu_zero = base_wind + nu
    inward_if_fixed_w_nu_zero = inward - nu
    assert 3 < base_wind < w_if_nu_zero < 6.6
    assert 0 < inward_if_fixed_w_nu_zero < inward < 1
    for w,i,nu_response in ((base_wind,inward,1),(w_if_nu_zero,inward,0),
                             (base_wind,inward_if_fixed_w_nu_zero,0)):
        assert abs(i-photon-w-nu_response*nu-v0)<1e-12
    wind_table = [3.96e-15, 3.17e-15]  # high-latitude McComas et al., Table 1
    return {"frozen_all_flavor_flux": {
                "solar_neutrino_energy_flux_W_m2":power_m2,"outflow_kg_s":nu_mass,
                "unit_1e_minus14_per_year_in_kg_s":kg_s_per_unit,
                "all_branch_mass_rate_in_that_unit":nu,
                "wind_uniform_1AU_flux_needed_kg_m2s":shifted_flux},
            "McComas_Ulysses_table_high_latitude": {
                "first_and_third_orbit_normalized_mass_flux_kg_m2s":wind_table,
                "shift_as_fraction_of_first_minus_third":shifted_flux/(wind_table[0]-wind_table[1]),
                "shift_as_fraction_of_third_orbit_value":shifted_flux/wind_table[1]},
            "two_local_track_null": {"pointwise_bound_to_mean":9, "examples":cases,
                "max_added_flux_kg_m2s_bound":9*shifted_flux},
            "general_sky_two_point_probe_null_preserving_dipole_and_quadrupole":transverse_null(),
            "same_measured_central_orbit_unit": {"photon":photon,"G_rate":0,"solar_orbit":v0,
                "A_wind_and_infall_neutrinos_couple":[base_wind,inward],
                "B_wind_and_infall_neutrinos_uncoupled_hidden_wind":[w_if_nu_zero,inward],
                "C_wind_and_infall_neutrinos_uncoupled_hidden_infall":[base_wind,inward_if_fixed_w_nu_zero]},
            "five_latitude_band_flux_rule":wind_rule(),
            "absolute_half_spacing_if_other_errors_zero":{
                "1AU_mean_mass_flux_kg_m2s":shifted_flux/2,"solar_wind_kg_s":nu_mass/2,
                "rate_1e_minus14":nu/2,"relative_to_A_wind":nu/2/base_wind}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=3e-12,abs_tol=1e-28),(a,b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args = parser.parse_args()
    result = model(json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig")))
    path = HERE/"independent_results.json"
    if args.write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    else:
        compare(result,json.loads(path.read_text(encoding="utf-8")))
        print("3732 independent wind angular null, band quadrature and mass budget verified")
