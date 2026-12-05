"""Daughter spin versus angular effects in the charged Lambda decay branch."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


def average_parent(eta, phase, lo, hi):
    normalization = hi - lo + eta * (hi**3 - lo**3) / 3
    numerator = ((1-lo**2)**1.5 - (1-hi**2)**1.5) / 3
    return math.sqrt(1-eta**2) * math.sin(math.radians(phase)) * numerator / normalization


def daughter(alpha, angle):
    # K is diagonal in the measured proton flight direction. The common
    # density 1/(4 pi) is used in the proof, not included in this matrix.
    plus = math.sqrt(1+alpha)
    minus = math.sqrt(1-alpha) * cmath.exp(1j*angle)
    s_wave, p_wave = (plus+minus)/2, (plus-minus)/2
    beta = 2*(s_wave*p_wave.conjugate()).imag
    gamma = abs(s_wave)**2 - abs(p_wave)**2
    assert abs(2*(s_wave*p_wave.conjugate()).real-alpha) < 1e-13
    assert abs(alpha**2+beta**2+gamma**2-1) < 1e-13
    inverse = [math.sqrt(1-abs(alpha))/component for component in (plus, minus)]
    assert max(abs(value) for value in inverse) < 1+1e-13
    # All four spin-partner amplitudes are retained, with one success factor.
    pair = [complex(1,2),complex(2,-3),complex(-3,1),complex(0,-1)]
    reversed_pair = [v * (plus,minus)[i//2] * inverse[i//2] for i,v in enumerate(pair)]
    assert max(abs(q-math.sqrt(1-abs(alpha))*p) for q,p in zip(reversed_pair,pair)) < 1e-13
    return beta, gamma


def compute():
    alpha = .754
    energy, mass, ratio, phase = 2.3960, 1.115683, .91, 42
    tau = (energy/(2*mass))**2
    eta = (tau-ratio**2)/(tau+ratio**2)
    lo, hi, b = .50, .75, .50
    py = average_parent(eta,phase,lo,hi)
    assert abs(py+average_parent(eta,phase,-hi,-lo)) < 1e-13
    factor = (math.asin(b)+b*math.sqrt(1-b*b))/(2*b)
    # Midpoint integration provides a separate check of the double angular cut.
    bins = 2000
    den = num = 0.
    for j in range(bins):
        c = lo+(j+.5)*(hi-lo)/bins
        num += math.sqrt(1-eta**2)*math.sin(math.radians(phase))*c*math.sqrt(1-c*c)
        den += 1+eta*c*c
    assert abs(num/den-py) < 1e-8
    bin_integral = sum(math.sqrt(1-(-b+(i+.5)*2*b/bins)**2) for i in range(bins))/bins
    assert abs(bin_integral-factor) < 2e-8
    cases = []
    for angle in (0, 90, 180):
        beta, gamma = daughter(alpha,math.radians(angle))
        cases.append({"phase_deg":angle,"transverse_along_parent":round(py*factor*gamma,10),
                      "transverse_cross":round(py*factor*beta,10)})
    # With an unread real spin-marking overlap g, undo the amplitude filter on
    # success and remove a known spin phase. Bell-pair fidelity is then (1+g)/2.
    examples = []
    for g in (0., .75, 1.):
        examples.append({"overlap":g,"average_transverse_length":py*factor*math.sqrt(1-alpha**2)*g,
                         "Bell_fidelity_after_amplitude_undo":(1+g)/2,
                         "perfect_recovery_probability":1-alpha if g==1 else 0.})
    tau2 = (2.9000/(2*mass))**2
    eta2 = (tau2-1.04**2)/(tau2+1.04**2)
    py2 = average_parent(eta2,148,lo,hi)
    return {"primary_BESIII_2025":{"sqrt_s_GeV":energy,"mass_Lambda_GeV":mass,
                 "R":ratio,"eta":eta,"phase_deg":phase,"alpha_Lambda_assumed":alpha,
                 "double_tag_yield_after_background":596,"double_tag_yield_width":24},
            "branch_and_full_direction_heralded_inverses":{"Lambda":1-alpha,
                 "both_equal_magnitude":(1-alpha)**2,"Jpsi_separate_centrals":[.750,-.758],
                 "Jpsi_Lambda":.250,"Jpsi_both_separate_central":(1-.750)*(1-.758)},
            "finite_new_polarimeter_menu":{"production_cos_theta_bin":[lo,hi],
                 "proton_abs_n_dot_y_cut":b,"ideal_fraction_of_each_theta_bin":b,
                 "mean_parent_polarization_magnitude":py,"mean_transverse_projection":factor,
                 "coherent_transverse_length":py*factor*math.sqrt(1-alpha**2),
                 "same_parent_effect_examples":cases,"unread_markers":examples,
                 "second_energy_GeV":2.9000,"second_energy_R":1.04,"second_energy_phase_deg":148,
                 "second_energy_coherent_transverse_length":py2*factor*math.sqrt(1-alpha**2),
                 "common_transfer_two_energy_ratio":py2/py},
            "independent_Cronin_Overseth_1963":{"useful_carbon_scatters":1156,
                 "alpha":[.62,.07],"beta":[.18,.24],"gamma":[.78,.06]}}


def tidy(obj):
    if isinstance(obj,float):
        return 0. if abs(obj)<1e-13 else round(obj,12)
    if isinstance(obj,list):
        return [tidy(value) for value in obj]
    if isinstance(obj,dict):
        return {key:tidy(value) for key,value in obj.items()}
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check = parser.parse_args().check
    results = tidy(compute())
    path = Path(__file__).with_name("independent_results.json")
    data = json.dumps(results,indent=2,allow_nan=False)+"\n"
    if check:
        if results != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("independent results differ")
    else:
        path.write_text(data,encoding="utf-8")
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
