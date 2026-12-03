"""Exact odd harmonic gaps and a four-station real, noncommuting replay."""

import argparse
import hashlib
import json
import math
from fractions import Fraction as Q
from pathlib import Path

import numpy as np


THETA = math.acos(1/math.sqrt(3))
NOMINAL = math.pi/2


def harmonics(limit):
    previous, current, scale = 1, -1, 1
    result = {}
    for n in range(1,limit+1):
        assert current % 3 == 2
        value = Q(scale+current,4*scale)
        assert (value == 0) == (n == 1)
        if n % 2:
            result[n] = value
        previous,current = current,-2*current-9*previous
        scale *= 3
    return result


def decimal_bound(x, digits, round_up):
    num,den = x.numerator*10**digits,x.denominator
    quotient = (num+den-1)//den if round_up else num//den
    return f"{quotient//10**digits}.{quotient%10**digits:0{digits}d}"


def certificate(values, limit):
    h, e = Q(1,20), Q(1,10000)
    nearest = min(range(3,limit+1,2),key=lambda n:abs(values[n]))
    residual = abs(values[nearest])
    lower = min(h*h, Q(4,13)*residual*residual)
    weight = min(Q(1), (e*e+Q(25,4)*e*e)/lower)
    return dict(rate_cap=limit, worst_odd=nearest,
                harmonic_residual_lower=decimal_bound(residual,12,False),
                squared_joint_gap_lower=decimal_bound(lower,14,False),
                outside_spectral_weight_upper=decimal_bound(weight,12,True))


def tidy(x):
    return 0. if abs(x)<1.e-12 else float(f"{x:.8g}")


def replay(rate, weight, bc_drift, cd_drift):
    # Quaternion left multiplications; each square is -I, and axes anticommute.
    j = np.array([[0,-1],[1,0]])
    qa = np.kron(np.eye(2),j)
    qb = np.kron(j, np.diag([1,-1]))
    matrices = [qa,qb,qa@qb]
    assert np.array_equal(qa@qb,-qb@qa)
    for m in matrices:
        assert np.array_equal(m@m,-np.eye(4))
    speeds = [np.array([1.,rate]), np.full(2,1+bc_drift),np.full(2,1+cd_drift)]
    initial = np.zeros((4,2,4))
    initial[0,:,0] = np.sqrt([1-weight,weight])

    def pulse(wave, pair, time):
        c = np.cos(speeds[pair]*time)[:,None]
        s = np.sin(speeds[pair]*time)[:,None]
        out = wave.copy()
        for u,v in ((pair,pair+1),(pair+1,pair)):
            out[u] = c*wave[u]+s*(wave[v]@matrices[pair].T)
        assert abs(np.linalg.norm(out)-1)<1.e-12
        return out

    split = pulse(initial,0,THETA)
    middle = pulse(pulse(split,1,NOMINAL/2),2,NOMINAL)
    finish = pulse(pulse(middle,1,NOMINAL/2),0,THETA)
    errors = [np.linalg.norm(pulse(initial,0,NOMINAL)[0]),
              np.linalg.norm(pulse(split,1,NOMINAL)[1]),
              np.linalg.norm(middle[2]),np.linalg.norm(finish[0])]
    ideal = initial[0]*(3*np.cos(THETA*speeds[0])[:,None]**2-1)/2
    limit = errors[3]+errors[2]+errors[1]/2
    assert np.linalg.norm(ideal) <= limit+1.e-12
    assert np.linalg.norm(ideal-finish[0]) <= errors[2]+errors[1]/2+1.e-12
    mean_square = 1-weight+weight*rate**2
    moment_bound = errors[0]**2/0.05**2+((math.sqrt(mean_square)+errors[0])**2-1)/8
    assert (weight if abs(rate-1)>=0.05 else 0) <= moment_bound+1.e-11
    return dict(rate=rate,other_sector_weight=weight,relative_bc_error=bc_drift,
                relative_cd_error=cd_drift,amplitudes=[tidy(x) for x in errors],
                exact_response=tidy(np.linalg.norm(ideal)), upper_response=tidy(limit),
                second_moment=tidy(mean_square),
                moment_weight_bound=tidy(min(1.,moment_bound)))


def run():
    values = harmonics(1001)
    assert values[3] == Q(8,9)
    trials = [(1.,0.,0.,0.),(3.,0.02,0.,0.),(833.,1.,0.,0.),
              (2.998,0.002,0.0005,-0.0003)]
    return dict(round=2673, half_width=0.05, assumed_rms_amplitude_limit_each=0.0001,
                exact_integer_certificates=[certificate(values,n) for n in (9,31,101,257,1001)],
                independent_four_site_model=[replay(*trial) for trial in trials])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = run()
    path = Path(__file__).with_name("independent_results.json")
    payload = json.dumps(data,indent=2)+"\n"
    if args.check:
        if data != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("2673 independent results differ")
    else:
        path.write_text(payload,encoding="utf-8")
    print("2673 independent PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
