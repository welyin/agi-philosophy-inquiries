"""One thermal two-level reader first samples the same Gauss-invariant edge cost, then its energy."""
import argparse
import json
from fractions import Fraction as F
from math import prod
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial


HOME_DIR = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def moment_bound():
    # N is a chi-squared variable with 10 degrees of freedom. Exact monomial moments.
    n = Polynomial([F(0), F(1)])
    var_c = 3*n/8 + n**2/16
    d_var_c = F(3, 4) + n/4
    second = var_c**2 + 3*n*d_var_c/8 + n**2*(F(1, 2)+2*d_var_c)/16
    envelope = (13+F(25,4)*n)/4 + (n**2+2*n+4)/4 + n + var_c/2 + second/4
    # Polynomial division may promote fractions to float in some NumPy versions.
    exact_coeff = [F(17,4), F(425,128), F(95,256), F(5,256), F(1,1024)]
    np.testing.assert_allclose([float(x) for x in envelope.coef], [float(x) for x in exact_coeff])
    square = [F(0)]*(2*len(exact_coeff)-1)
    for i, a in enumerate(exact_coeff):
        for j, b in enumerate(exact_coeff):
            square[i+j] += a*b
    return sum(val*prod(10+2*r for r in range(k)) for k,val in enumerate(square))


def run():
    cfg = read(HOME_DIR/"inputs.json")
    old = read(HOME_DIR/cfg["old_detector"])
    history = {row["history"]:row["flag"] for row in old["cases"]}
    a,b = cfg["kinetic_a"],cfg["casimir_b"]
    theta,delta = cfg["phase_area"],cfg["energy_probe_time"]
    assert (a,b,theta,delta,cfg["kappa"],cfg["mismatch_variance"]) == (.25,.5,.5,2**-24,1,1)
    assert cfg["tested_c"] == [0,.25] and cfg["common_variances"] == [1,2]
    assert cfg["second_moment_bound_domain"].startswith("s=t=1")
    selected={}
    cp,cz = cfg["competitor_common_and_difference_coefficients"]
    for hist,p in history.items():
        rows=[]
        for s in cfg["common_variances"]:
            t=cfg["mismatch_variance"]
            cost=(1-2j*theta*t)**-2
            alt=(1-2j*theta*cz*t)**-2*(1-2j*theta*cp*s)**-2
            rows.append({"common_variance":s,"ramsey_probability":(1+(1-2*p)*cost.imag)/2,
                         "competitor_probability":(1+(1-2*p)*alt.imag)/2})
        assert rows[0]["ramsey_probability"] == rows[1]["ramsey_probability"]
        selected[hist]=rows
    sdelta = selected["positive_temperature_hot"][0]["ramsey_probability"]-selected["matched"][0]["ramsey_probability"]
    sep=sdelta-cfg["detector_prep_error"]-2*cfg["first_probability_error"]
    assert sep > .0127
    rival_delta=abs(selected["matched"][0]["competitor_probability"]-selected["matched"][1]["competitor_probability"])
    assert rival_delta > .03

    # Positive and finite mean energization for both uncertainty choices.
    e0=9.5+4+2.5*a
    c4=24*15/16
    assert c4==22.5
    m2=moment_bound()
    prob_eps=cfg["energy_effect_probability_error"]
    row_width=delta*float(m2)/2+2*prob_eps/delta
    contrast_width=8*row_width
    response=[]
    for c in cfg["tested_c"]:
        quadratic=16*a+3*b+9*c/4
        energies=[e0+(quadratic*t*t+c*c4*t**4)/2 for t in (0,theta,2*theta)]
        signature=energies[2]-4*energies[1]+3*energies[0]
        np.testing.assert_allclose(signature,6*c*c4*theta**4)
        response.append({"L_squared_coefficient":c, "post_first_gate_source_energies":energies,
                         "finite_difference":signature,
                         "certified_interval_for_observed_difference":[signature-contrast_width,signature+contrast_width],
                         "finite_probe_Y_probability_intervals":[[(1+delta*(mu-row_width))/2,(1+delta*(mu+row_width))/2]
                                                                for mu in energies]})
    separation=response[1]["finite_difference"]-response[0]["finite_difference"]-2*contrast_width
    assert separation > 2.03
    return {"round":2804,"conditional_cost_probabilities":selected,
            "p_history_signal_lower_with_errors":sep,"wrong_cost_width_signal_matched":rival_delta,
            "second_moment_bound_fraction":str(m2),"second_moment_upper":float(m2),
            "estimated_energy_half_width":row_width,"contrast_half_width":contrast_width,
            "finite_difference_interval_separation":separation,
            "largest_L_squared_coefficient_indistinguishable_at_zero_reading":contrast_width/(6*c4*theta**4),
            "kinetic_signatures":response}


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            verify(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            verify(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    result=run()
    path=HOME_DIR/"results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        verify(result,read(path))
    print(json.dumps(result))
