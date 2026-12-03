"""Local temperatures, finite resonant contacts and the clamp calorimeter."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def pulse(i, j, theta):
    u = np.eye(4, dtype=complex)
    u[i, i] = u[j, j] = math.cos(theta)
    u[i, j] = u[j, i] = -1j * math.sin(theta)
    return u


def boson_entropy(n):
    if n == 0:
        return 0.
    return (1+n)*math.log1p(n)-n*math.log(n)


def rounded(x):
    value = round(float(x), 12)
    return value if value else 0.


def packet_count(n, outgoing):
    # N_receiver before and after the first two contacts are independent.
    r = n/(1+n)
    s = outgoing/(1+outgoing)
    same = (1-r)*(1-s)/(1-r*s)
    positive = same*s/(1-s)
    negative = same*r/(1-r)
    assert abs(same+positive+negative-1) < 1e-14
    # Independent explicit sum of the two energy records. Residual includes
    # every omitted trial, with no finite occupation cut in the saved formulas.
    hist = np.zeros(3)
    for before in range(40):
        for after in range(40):
            direction = 0 if after > before else (1 if after == before else 2)
            hist[direction] += float((1-r)*(1-s))*float(r)**before*float(s)**after
    assert max(abs(hist-np.array([float(positive),float(same),float(negative)]))) < 2e-12
    return {"positive_zero_negative":[str(x) for x in (positive,same,negative)],
            "one_up_over_one_down":str(s/r)}


def tested_branch(n, omega, omega_prime, mass, sigma, coherence):
    # Entries of C are <b_j^dagger b_i>, so C' = U C U^dagger.
    c = float(coherence)
    initial = float(n)*np.eye(4, dtype=complex)
    initial[1,2] = initial[2,1] = c
    first = pulse(0,1,math.pi/2)
    second = pulse(0,2,sigma*math.pi/4)
    reset = pulse(0,3,math.pi/2)
    current = initial
    for u, address in [(first,1), (second,2), (reset,3)]:
        assert abs(current[0,address].real) < 1e-14
        current = u @ current @ u.conj().T
        assert abs(current[0,address].real) < 1e-14
        assert np.allclose(np.trace(current),np.trace(initial))
        if address == 2:
            middle = current.copy()
    occupation = n+sigma*coherence
    assert np.isclose(middle[0,0],float(occupation))
    assert np.isclose(current[0,0],float(n))
    assert np.allclose(current[0,1:],0)
    delta_n = occupation-n
    q = float(delta_n)*omega
    assert np.isclose((2*float(n)-np.trace(middle[1:3,1:3]).real)*omega,q)
    assert np.isclose((current[3,3].real-float(n))*omega,q)
    residual = boson_entropy(float(occupation))-boson_entropy(float(n))-float(delta_n)*math.log1p(1/float(n))
    return {"occupation_before_third":str(occupation),
            "mean_clamp_energy_from_first_pair_J":rounded(q),
            "mean_clamp_energy_from_third_J":rounded(-q),
            "holding_force_on_coordinate_lambda_change_J":rounded(-omega_prime*float(delta_n)),
            "midpoint_position_variance_ell2":rounded((float(occupation)+0.5)/(mass*omega)),
            "delta_S_over_k_minus_beta_Q":rounded(residual),
            "pair_calorimeter":packet_count(n,occupation)}


def run():
    original = json.loads((HERE/"../2114/inputs.json").read_bytes())
    clamp = json.loads((HERE/"inputs.json").read_bytes())
    mass, omega0 = original["mass"], original["omega"]
    assert original["mean_thermal_quanta"] == .5
    assert clamp["benchmark"]["omega_c_over_omega0_at_end"] == 2
    assert clamp["swept_width_l"] * clamp["stage_travel_l"] == 4
    assert clamp["temperature_ratio"] == 2
    assert np.isclose(clamp["cold_temperature_in_E0"],1/math.log(3))
    omega = clamp["benchmark"]["omega_c_over_omega0_at_end"]*omega0
    table = {}
    for temperature, n, multiplier in [("T1",Fraction(1,8),1),("T2",Fraction(1,2),2)]:
        assert np.isclose(float(n),1/math.expm1(omega*math.log(3)/(omega0*multiplier)))
        table[temperature] = {name:tested_branch(n,omega,omega0,mass,s,c)
                              for name,s,c in [("plus",1,n),("minus",-1,n),
                                               ("independent",1,Fraction(0))]}
    return {"lambda":1,"omega_at_fixed_clamp":omega,"common_swept_mean_area_ell2":4,
            "lambda_area_increment_during_three_pulses":0,"branch_readouts":table,
            "maximum_missing_probability_explicit_count_grid":rounded(2**-40+3**-40)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(run(),indent=2,sort_keys=True)+"\n").encode()
    target = HERE/"independent_results.json"
    if args.check:
        assert target.read_bytes()==raw, "stored clamp double count differs"
    else:
        target.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
