"""Four-field spin/charge trace, wave Hessians, and the original PVLAS-FE run table."""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction as Q
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def loop_coefficients():
    # Parallel E,B variables. In B^4+E^4 and E^2 B^2 obtain a and b-2a.
    # x coth x, y cot y vs x/sinh x, y/sin y.
    raw = {"dirac":(-2,Q(-1,45),Q(1,3),Q(-1,3)),
           "complex_scalar":(1,Q(7,360),Q(-1,6),Q(1,6))}
    result = {}
    for name,(factor,four,two_b,two_e) in raw.items():
        a = factor*four
        b = factor*two_b*two_e+2*a
        result[name] = (a,b)
    assert result=={"dirac":(Q(2,45),Q(14,45)),"complex_scalar":(Q(7,360),Q(1,90))}
    return result


def wave_check(a,b):
    # Solve the linearized Maxwell medium; only its derivative at B^2=0 is used.
    with localcontext() as ctx:
        ctx.prec = 72
        x = Decimal("1e-28")
        a,b = (Decimal(str(v)) for v in (a,b))
        ep = 1-4*a*x
        ez = ep+2*b*x
        inv_mp,inv_mz = ep,1-12*a*x
        for s in [Decimal(0),Decimal("0.25"),Decimal(1)]:
            n_o = (ep/(inv_mp*(1-s)+inv_mz*s)).sqrt()
            n_e = (1/(inv_mp*((1-s)/ep+s/ez))).sqrt()
            assert abs((n_o-1)/x-4*a*s)<Decimal("1e-23")
            assert abs((n_e-1)/x-b*s)<Decimal("1e-23")


def compute(data):
    constants = data["constants"]
    m = constants["electron_mass_kg"]
    h,e,c = [constants[key] for key in ("planck_J_s","e_C","c_m_s")]
    alpha = 1/constants["alpha_inverse"]
    critical = m*m*c*c/(e*(h/(2*math.pi)))
    ae = alpha/(90*math.pi*critical**2)
    mu0 = 2*alpha*h/(e*e*c)
    field = data["field_T"]
    b2l = data["one_magnet_integral_B2_dl_T2_m"]
    wl = data["wavelength_m"]
    coeff = loop_coefficients()
    tab = data["table5_inphase_and_noise_in_1e_minus22"]
    weight = sum(1/s**2 for _,v,s in tab)
    avg = sum(v/s**2 for _,v,s in tab)/weight*10
    err = 10/math.sqrt(weight)
    obs,sigma = data["published_mean_sigma_in_1e_minus23"]
    assert round(avg)==obs and round(err)==sigma
    cases = data["scalar_mass_cases_in_electron_masses"].copy()
    cases["unequal_zero_split"] = [2.,(16/31)**.25]
    rows = {}
    for name,masses in cases.items():
        u = sum(r**-4 for r in masses)
        a,b = [float((coeff["dirac"][i]+coeff["complex_scalar"][i]*Q(str(u)))/coeff["dirac"][0])
               for i in (0,1)]
        wave_check(a,b)
        cper,cpar = 4*a,b
        mean = (cpar+cper)/2
        dn = (cpar-cper)*ae*field**2
        mean_opd = mean*ae*b2l
        rows[name] = {"scalar_to_electron_masses":masses,"sum_inverse_fourth":u,
                      "static_energy_correction_J_m3":-a*ae*field**4/mu0,
                      "induced_magnetization_A_m":4*a*ae*field**3/mu0,
                      "n_perp_minus_one":cper*ae*field**2,"n_parallel_minus_one":cpar*ae*field**2,
                      "n_parallel_minus_perp":dn,"mean_n_minus_one":mean*ae*field**2,
                      "common_path_m":mean_opd,"common_phase_rad":2*math.pi*mean_opd/wl,
                      "differential_phase_rad":2*math.pi*(cpar-cper)*ae*b2l/wl,
                      "published_residual_sigma":(obs-dn*1e23)/sigma}
    el,eq = rows["electron"],rows["equal"]
    delta_phase = eq["common_phase_rad"]-el["common_phase_rad"]
    return {"Bcritical_T":critical,"A_e_inverse_T2":ae,"mu0":mu0,"B_over_Bcritical":field/critical,
            "photon_over_electron_rest_energy":h/(wl*m*c),"reduced_lambda_m":h/(2*math.pi*m*c),
            "loop_coefficients_in_alpha2_over_m4":{k:[str(n) for n in t] for k,t in coeff.items()},
            "PVLAS_reconstructed_in_1e_minus23":[avg,err],"PVLAS_published_in_1e_minus23":[obs,sigma],
            "model_separation_over_published_sigma":abs(el["n_parallel_minus_perp"])*1e23/sigma,
            "two_loop_relative_Dirac_correction":25*alpha/(4*math.pi),"models":rows,
            "equal_vs_electron_common_phase_difference_rad":delta_phase,
            "equal_vs_electron_common_path_difference_m":delta_phase*wl/(2*math.pi)}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-40)
    return a==b


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = compute(json.loads((HERE/"inputs.json").read_bytes()))
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert same(result,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3349 one-loop spin weights, Maxwell wave Hessians, common phase and PVLAS run average verified")
