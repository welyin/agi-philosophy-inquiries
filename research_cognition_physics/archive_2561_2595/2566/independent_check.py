"""Finite return sequence on the actual eight-word component. Standard library only."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


WORDS = ("102120", "021201", "021120", "102201", "111111", "011211", "121101", "002220")
A, B, U, V, MID = range(5)


def rotate(vec, pairs, angle):
    c, s = math.cos(angle), -1j * math.sin(angle)
    for i, j in pairs:
        first, second = vec[i], vec[j]
        vec[i], vec[j] = c*first+s*second, s*first+c*second


def forward_word(start, steps, alpha, phase):
    vec = [0j]*len(WORDS)
    vec[start] = 1
    # Actual two occupation-one phase gates; keep a common phase convention.
    phase_d = [cmath.exp(-1j*phase*(2-int(w[0]=="1")-int(w[3]=="1"))) for w in WORDS]
    phase_d[B] *= cmath.exp(2j*phase)
    phase_d[MID] *= cmath.exp(-2j*phase)
    for _ in range(steps):
        rotate(vec, ((A,U),(V,B)), alpha/2)
        rotate(vec, ((A,V),(U,B)), alpha/2)
        vec = [r*s for r,s in zip(vec,phase_d)]
    return vec


def pulse_max(e, leak, alpha):
    # |leak*cos(theta)-i*e*sin(theta)|^2 is a single sinusoid.
    k = (abs(leak)**2-abs(e)**2)/2
    d = (leak.conjugate()*(-1j*e)).real
    angles = [0., alpha]
    base = math.atan2(d,k)/2
    angles.extend(x for n in range(-2,3) if 0 < (x:=base+n*math.pi) < alpha)
    return max(abs(leak*math.cos(x)-1j*e*math.sin(x))**2 for x in angles)


def record(steps):
    phase = math.pi/2-2*math.pi/steps
    alpha = math.acos(math.cos(math.pi/4)/math.cos(phase/2))
    e, leak = 1+0j, 0j
    peak = 0.
    for _ in range(4):  # after four steps both components acquire a common phase
        peak = max(peak, pulse_max(e,leak,alpha))
        e, leak = (math.cos(alpha)*e-1j*math.sin(alpha)*leak,
                   cmath.exp(-1j*phase)*(math.cos(alpha)*leak-1j*math.sin(alpha)*e))
    assert abs(leak) < 1e-13
    tolerance = 3e-10
    for i in (A,B,MID,5,6,7):
        out = forward_word(i,steps,alpha,phase)
        target = {A:B,B:A}.get(i,i)
        expected_phase = -1 if i in (A,B) else 1
        err = sum(abs(z-(expected_phase if j==target else 0))**2 for j,z in enumerate(out))
        assert err < tolerance**2
    upper = min(1.,((1+math.sqrt(2))*math.sin(alpha))**2)
    assert peak <= upper+1e-13
    return {"steps":steps, "rail_rotation_alpha":round(alpha,11),
            "exact_continuous_peak_for_worst_good_input":round(peak,10),
            "peak_for_named_A":round(peak/2,10),
            "proven_worst_input_bound":round(upper,10),
            "rails_exposure_units_hbar_over_g":round(steps*alpha/2,10),
            "four_store_full_transfer_pulses":2*steps}


def build():
    return {"round":2566, "words":list(WORDS), "cases":[record(m) for m in (16,64,256,1024,4096)],
            "separate_product_rails_exact_transport_minimum_peak":0.5}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    raw=(json.dumps(build(),ensure_ascii=False,indent=2)+"\n").encode()
    out=Path(__file__).with_name("independent_results.json")
    if p.parse_args().check:
        if out.read_bytes()!=raw:
            raise SystemExit("independent results differ")
    else:
        out.write_bytes(raw)
    print("2566 independent",hashlib.sha256(raw).hexdigest()[:12])
