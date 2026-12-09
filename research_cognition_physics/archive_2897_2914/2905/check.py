"""Weak displacement of the physical mode already calibrated in rounds 2886 and 2887."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def cumulant_bound(c, b_over_n):
    # The centered signs have zero mean. Cancel the linear term before summation.
    signs = [(-1-c,(1-c)/2),(1-c,(1+c)/2)]
    excess = math.fsum(p*q*(math.expm1(2*b_over_n*x*y)-2*b_over_n*x*y)
                       for x,p in signs for y,q in signs)
    return math.log1p(excess)


def entropy_block(mat):
    spectrum = np.linalg.eigvalsh(mat)
    assert spectrum[0] > -2e-15
    positive = spectrum[spectrum>0]
    return float(-positive @ np.log(positive))


def fock_information(n, b, c, size):
    # Number matrix of D(sqrt(b)) thermal(n) D^dagger from its Husimi function.
    r = 1/(1+n)
    alpha = math.sqrt(b)
    pp = np.zeros((size,size))
    for i in range(size):
        for j in range(i+1):
            total = math.fsum(math.comb(i,k)*math.comb(j,k)*math.factorial(k)
                              *(1-r)**k*(r*alpha)**(i+j-2*k)
                              for k in range(j+1))
            pp[i,j] = pp[j,i] = r*math.exp(-r*b)*total/math.sqrt(math.factorial(i)*math.factorial(j))
    parity = np.array([(-1)**k for k in range(size)])
    mm = pp*parity[:,None]*parity
    mixture = (1+c)*pp/2+(1-c)*mm/2
    info = entropy_block(mixture)-entropy_block(pp)
    # Uniform bound on the unpinched tail. The two displaced branches have the same count law.
    z = 24.
    det = 1-(z-1)*n
    assert det > 0
    tail = z**(-size)*math.exp(b*(z-1)/det)/det
    correction = -tail*math.log(tail)-(1-tail)*math.log1p(-tail)+tail*math.log(2)
    return info,correction


def calculate():
    cfg = read("inputs.json")
    old, modes, reader = read(cfg["mode"]), read(cfg["mode_verification"]), read(cfg["reader"])
    settings = read(cfg["reader_settings"])
    write = read(cfg["write_settings"])
    grav = read(cfg["geometry"])
    g, h, u = modes["G_H_U"]
    dg, dh, du = modes["frequency_form_and_roundoff_bounds"][:3]
    overlap = reader["overlap"]
    nu = math.sqrt(u*h)/(2*g)
    nu_lo = math.sqrt((u-du)*(h-dh))/(2*(g+dg))
    nu_hi = math.sqrt((u+du)*(h+dh))/(2*(g-dg))
    n = nu-.5
    s = settings["probe_strength"]
    lam = write["early_strength"]
    b0 = nu*(lam*overlap)**2/(4*h)
    b0_hi = nu_hi*(lam*(overlap+1e-13))**2/(4*(h-dh))
    k = math.log1p(1/n)
    v = math.exp(-s*s*h/4)
    theta0 = s*lam*overlap/2
    assert abs(v*math.sin(theta0)-old["correlation"])<2e-10
    assert abs(k*b0-old["one_mode"]["mean_modular_gain"])<2e-10
    baseline,cut_error = fock_information(n,b0,0,cfg["fock_block_size"])
    assert modes["certified_mode_Holevo_interval"][0] <= baseline <= modes["certified_mode_Holevo_interval"][1]
    assert cut_error<1e-12
    base_lo,base_hi = old["one_mode"]["modular_gain_interval"]
    rows = []
    for a in cfg["amplitude_scales"]:
        b = a*a*b0
        theta = a*theta0
        for c in cfg["sign_means"]:
            variance = 1-c*c
            upper = cumulant_bound(c,a*a*b0_hi/(nu_lo-.5))*(1+1e-12)
            drop = 2*v*math.fsum((1+z*c)/2*math.sin((z-c)*theta/2)**2 for z in [-1,1])
            pinsker = drop**2/2
            leading = variance*k*b
            visibility_deficit = v*v*variance*math.sin(theta)**2
            linear_port_prediction = k*b0*visibility_deficit/(v*theta0)**2
            port_error_allowance = upper + leading*theta**2/3
            bound = [max(0,variance*a*a*base_lo-upper), variance*a*a*base_hi]
            direct, trunc = fock_information(n,b,c,cfg["fock_block_size"])
            centered = leading-direct
            assert bound[0]-2e-13 <= direct <= bound[1]+2e-13
            assert pinsker-2e-13 <= centered <= upper+2e-13
            assert abs(linear_port_prediction-direct) <= port_error_allowance+2e-13
            assert trunc < 1e-12
            rows.append({"scale":a,"sign_mean":c,"mean_field_work_over_mh":a*a*old["deterministic_and_mixed_added_field_energy"],
                         "first_order_radar_s":a*a*grav["radar_first_response_s"],"modular_energy":k*b,
                         "entropy_leading":leading,"centered_relative_entropy_upper":upper,
                         "centered_pinsker_nominal":pinsker,"analytic_entropy_interval":bound,
                         "fock_entropy_increment_nominal":direct,"fock_tail_entropy_upper_at_nominal":trunc,
                         "relative_entropy_to_vacuum_nominal":k*b-direct,
                         "read_X":v*math.cos(theta),"read_Y":c*v*math.sin(theta),
                         "visibility_deficit":visibility_deficit,
                         "entropy_linear_in_visibility_deficit":linear_port_prediction,
                         "nominal_visibility_law_error_bound":port_error_allowance,
                         "read_idle_minus_on_X":2*v*math.sin(theta/2)**2})
    trials = math.ceil(2*math.log(2*cfg["menus_simultaneous"]/cfg["probability_of_failure"])
                       /cfg["probe_statistical_halfwidth"]**2)
    return {"thermal_occupation":n,"modular_spacing":k,"occupation_shift_at_unit_write":b0,
            "idle_X":v,"entropy_per_visibility_deficit_at_zero":k*b0/(v*theta0)**2,
            "full_strength_entropy_regression":baseline,
            "starts_each_for_declared_three_means":trials,"rows":rows}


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
        assert math.isclose(a,b,rel_tol=4e-9,abs_tol=3e-15 if abs(a)>1e-18 else 1e-60),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calculate()
    if parser.parse_args().check:
        compare(data,read("results.json"))
        print("2905 weak signed writes, entropy bounds, pointer ports and regression passed")
    else:
        (HERE/"results.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
