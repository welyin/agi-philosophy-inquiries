"""Certified same-state pointer signal on a matter-loaded homogeneous torus."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))

def sine_moment(power):
    # Integral x**power * cos(pi*x/2) by the rapidly convergent cosine series.
    z = math.pi / 2
    return math.fsum((-1)**j * z**(2*j) / (math.factorial(2*j)*(2*j+power+1)) for j in range(16))

def calculate():
    cfg = read("inputs.json")
    old = read(cfg["prior"])
    geometry = read(cfg["geometry"])
    shapes = read(cfg["shapes"])["rectangles_in_inverse_higgs_mass"]
    T = cfg["T_in_inverse_mass"]
    h = cfg["hubble_cap_over_mass"]
    t_end = T * max(cfg["relative_window"])
    kappa = old["dimensionless_einstein_coupling"]
    a = geometry["initial_spacing_times_mass"]
    p = cfg["axial_continuum_wavenumber_over_mass_in_pi"] * math.pi
    k = 2*math.sin(p*a/2)/a
    g = math.pi/(4*T)
    histories = {}
    for name, lengths in shapes.items():
        V = math.prod(lengths) * geometry["normal_length_in_inverse_mass"]
        mode_ids = [round(p*length/(2*math.pi)) for length in lengths]
        assert all(abs(2*math.pi*j/length-p)<1e-12 for j,length in zip(mode_ids,lengths))
        assert all(0<2*j<length/a for j,length in zip(mode_ids,lengths))
        base = old["histories"][name]
        photon_pointer_rho = (4*k + cfg["pointer_rest_energy_over_mass"]+g)/V
        rho = base["initial_energy_density_over_m4"] + photon_pointer_rho
        h0 = math.sqrt(kappa*rho/3)
        A = h*t_end
        rho_max = rho*math.exp(6*A)
        hup = h0 + t_end * (3*kappa*rho_max+3*h*h)
        assert hup < h
        # Einstein difference, including the full Maxwell apparatus and pointer.
        pair_log_b_bound = kappa*rho_max*math.exp(3*A)*t_end**2
        # Four real polarizations' squeeze generators have s=(H_other-H_z)/2.
        squeeze_L1 = 2*pair_log_b_bound
        K2 = (math.sqrt(12)+math.sqrt(2))/2
        # Moving-basis contact W*YW differs on the code support by <=2||(W-I)P2||.
        evolution_norm_error = K2*squeeze_L1*(1+2*g*t_end)
        d0 = base["initial_directional_pressure_difference_over_m4"]
        psum = sum(base["initial_pressures_over_m4"][:2])
        d_app = 2*photon_pointer_rho*math.exp(6*A)
        slope = psum*10*h*math.exp(10*A)
        integrating = math.exp(4*A)
        const_err = abs(d0)*math.expm1(4*A) + integrating*d_app
        linear_err = integrating*slope
        # t^2/2 and t^3/6 result from twice integrating source errors.
        J2,J3 = sine_moment(2),sine_moment(3)
        nominal = -k*kappa*d0*T**3*J2
        geom_error = k*kappa*(const_err*T**3*J2 + linear_err*T**4*J3/3)
        integrated_half_phase = (k*kappa/2)*((abs(d0)+const_err)*t_end**3/3 + linear_err*t_end**4/12)
        # Dyson series in the commutator superoperator after the autonomous contact.
        nonlinear = 2*integrated_half_phase**2*math.exp(2*integrated_half_phase)
        # For a possible shift in final reading time the sine kernel is 2g-Lipschitz.
        # On the excess or missing strip sin(2g*delay) <= 2g*|t_final-T|.
        timing = 4*g*max(abs(x-1) for x in cfg["relative_window"])*T*integrated_half_phase
        total_err = geom_error + 2*evolution_norm_error + nonlinear + timing + 1e-12
        square = name=="square"
        histories[name] = {"integer_modes":mode_ids,"initial_H_over_m":h0,"bootstrap_H_over_m":hup,
                          "added_energy_over_m":photon_pointer_rho*V,
                          "pair_log_scale_bound":pair_log_b_bound,"squeeze_L1_bound":squeeze_L1,
                          "wave_model_state_norm_error":evolution_norm_error,
                          "pointer_linear_center":nominal,"geometry_error":geom_error,
                          "quadratic_response_error":nonlinear,"time_read_error":timing,
                          "pointer_mean_interval":([0,0] if square else [nominal-total_err,nominal+total_err])}
    low = histories["narrow"]["pointer_mean_interval"][0]
    allowance=cfg["terminal_mean_read_error_per_menu"]
    gap=low-2*allowance
    assert gap>0
    # Mean of +/-1 signs on two independent ensembles, opposite midpoint thresholds.
    sufficient=math.ceil(8*math.log(4/cfg["total_sampling_failure"])/gap**2)
    return {"dimensionless_lattice_wavenumber":k,"meter_coupling_over_m":g,
            "proper_time_s":T*old["proper_time_seconds"],"histories":histories,
            "post_budget_mean_separation":gap,"independent_preparations_per_shape_sufficient":sufficient}

def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(x,b[k]) for k,x in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-12,abs_tol=1e-38)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    testing = parser.parse_args().check
    result=calculate()
    if testing:
        assert same(result,read("results.json"))
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(result["histories"]["narrow"]["pointer_mean_interval"],result["post_budget_mean_separation"])
