"""Fixed populated visits and the physical 53 orientation/return for a three-level task."""
import argparse
import cmath
import hashlib
import importlib.util
from itertools import permutations
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SETTINGS = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2]/SETTINGS["topic_router_source"]))
from seed_orientation_join import J, scatter_write_unscatter
from quantum_recursive_ports import ENCODE

K = np.kron
I = np.eye(3)
EYE2 = np.eye(2)
X2 = np.array([[0., 1.], [1., 0.]])
Z2 = np.diag([1., -1.])
P0, P1 = np.diag([1., 0.]), np.diag([0., 1.])
ZERO = np.array([[1.], [0.]])
OMEGA = cmath.exp(2j*math.pi/3)
SHIFT = np.roll(I, 1, axis=0)
CLOCK = np.diag([1., OMEGA, OMEGA**2])


def same(x, y):
    if not np.allclose(x, y, rtol=0, atol=2e-12):
        raise AssertionError(float(np.max(abs(x-y))))


def wire(first, middle, last):
    """All unknown operators act on slot D, tensored with identities on m and S."""
    swap = np.eye(9).reshape(3,3,9).swapaxes(0,1).reshape(9,9)
    route_1 = K(P0, np.eye(9))+K(P1, swap)
    route_0 = K(P1, np.eye(9))+K(P0, swap)
    force = lambda u: K(EYE2, K(u, I))
    circuit = (route_0@force(last)@route_0@force(middle)
               @route_1@force(first)@route_1)
    branch0 = K(middle@first, last)
    branch1 = K(last@middle, first)
    same(circuit, K(P0,branch0)+K(P1,branch1))
    return circuit, branch0, branch1


def verify_root(circuit, left, right, phase):
    # Unknown neutral root decoded into A, B cleared, original D/S remain arbitrary.
    cnot = np.eye(4)[[0,1,3,2]]
    h = (X2+Z2)/np.sqrt(2)
    decode = K(Z2,EYE2)@cnot@K(h,EYE2)@cnot
    injection = decode@ENCODE
    same(injection, K(EYE2,ZERO))
    seed = np.zeros((2,4,4,2,4))
    seed[0,:,0,0,:] = np.eye(4)
    joined = scatter_write_unscatter(seed)
    F = joined[0,:,0,:,:].reshape(8,4)
    same(scatter_write_unscatter(joined, inverse=True), seed)
    analyse = np.diag([1, cmath.exp(-1j*phase)])
    cleanup = K(EYE2,P0)+K(J.T,P1)
    output = (K(cleanup@F.T,np.eye(9)) @ K(np.eye(4),K(analyse,np.eye(9))@circuit)
              @ K(F@injection, np.eye(9)))
    even = (left+cmath.exp(-1j*phase)*right)/2
    odd = (left-cmath.exp(-1j*phase)*right)/2
    same(output, K(EYE2, np.vstack((even, odd))))


def singlet():
    psi = np.zeros((3,3,3))
    for perm in permutations(range(3)):
        inversions = sum(perm[i]>perm[j] for i in range(3) for j in range(i+1,3))
        psi[perm] = (-1)**inversions/math.sqrt(6)
    return psi


def second_generation():
    spec = importlib.util.spec_from_file_location("round2186", HERE.parent/"2186"/"check.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    star, chain, blank = original.assemblies()
    _, decoded = original.actual_descendants()
    prep = chain@blank@decoded
    same(prep, star@blank@decoded)
    cleanup = original.on(original.CJ.T, (1,0), 5)@original.on(original.CJ.T, (2,0), 5)
    circ, left, right = wire(SHIFT,CLOCK,SHIFT)
    components = [circ[:9,:9], circ[9:,9:]]
    records = {}
    for reading in ("second_relative", "unconverted_parent_relative"):
        effects = [original.on(p, (4,), 5) for p in (P0,P1)]
        if reading == "unconverted_parent_relative":
            effects = [original.on(np.diag([1,0,0,1]), (3,4), 5)]
            effects.append(np.eye(32)-effects[0])
        for phase in (0., math.pi/2):
            out = sum(cmath.exp(-1j*j*phase)*K(cleanup@chain.T@e@prep, components[j])
                      for j, e in enumerate(effects))
            if reading == "second_relative":
                expected = np.zeros_like(out)
                for c in range(2):
                    suffix = np.eye(16)[:,4*c:4*c+1]  # B,C,u,v = 0,c,0,0
                    business = (left+(-1)**c*cmath.exp(-1j*phase)*right)/2
                    expected += K(K(EYE2,suffix),business)
                same(out, expected)
            same(out.conj().T@out, np.eye(18))
            if phase == 0:
                bc = (abs(out.reshape(2,2,2,2,2,9,18))**2).sum(axis=(0,3,4,5,6))/18
                records[reading] = [number(x) for x in bc.ravel()]
    same(records["second_relative"], [0.25,0.75,0.,0.])
    same(records["unconverted_parent_relative"], [0.25,0.,0.,0.75])
    return records


def analyse(first, middle, last):
    circuit, left, right = wire(first, middle, last)
    for angle in (0., math.pi/2):
        verify_root(circuit, left, right, angle)
    trace = lambda u: np.trace(u)/3
    ideal = trace((middle@first).conj().T@(first@middle))
    observed = np.trace(left.conj().T@right)/9
    s = trace(first.conj().T@last)
    r = abs(s)**2
    same(observed, trace((middle@first).conj().T@(last@middle))*s.conjugate())
    alt = singlet()
    amp0 = np.vdot(alt, np.einsum("ai,bj,ck,ijk->abc", last,first,first,alt))
    amp1 = np.vdot(alt, np.einsum("ai,bj,ck,ijk->abc", first,first,first,alt))
    same(amp0, np.linalg.det(first)*s)
    same(amp1, np.linalg.det(first))
    # Direct overlap on D's neutral pair, S's triplet with two additional A visits.
    pair = np.eye(3).ravel()/math.sqrt(3)
    def history(data_op, aux_op):
        return np.outer(K(data_op,I)@pair,
                        np.einsum("ai,bj,ck,ijk->abc", aux_op, first, first, alt).ravel())
    same(np.vdot(history(middle@first,last),history(last@middle,first)), observed)
    bound = math.sqrt(max(0, r*(1-r)*(1-abs(ideal)**2)))
    if abs(observed-r*ideal)>bound+2e-12:
        raise AssertionError("moment bound failed")
    minus = SETTINGS["thermal_readout_P_s_minus"]
    heat_read = 0.
    for sign, fraction in [(-1, minus), (1, 1-minus)]:
        t = sign*math.pi/3
        verify_root(circuit, left, right, t)
        heat_read += fraction*(1+(cmath.exp(-1j*t)*observed).real)/2
    im_recovered = (2*heat_read-1-observed.real/2)/((1-2*minus)*math.sin(math.pi/3))
    same(im_recovered, observed.imag)
    return {"source_B0_with_1985_thermal_phase": number(heat_read),
            "Im_recovered_from_two_original_B_readings": number(im_recovered),
            "geometric_trace": complex_pair(ideal), "observed_trace": complex_pair(observed),
            "singlet_return_given_fixed_0": number(abs(amp0)**2),
            "singlet_return_given_fixed_1": number(abs(amp1)**2),
            "source_B0_X": number((1+observed.real)/2),
            "source_B0_Y": number((1+observed.imag)/2)}


def number(x):
    return round(float(x), 12)


def complex_pair(z):
    return [number(z.real), number(z.imag)]


def run():
    theta = math.acos(SETTINGS["repeat_test_cos_theta"])
    drift = np.diag([1, np.exp(1j*theta), np.exp(-1j*theta)])
    out = {"Weyl": analyse(SHIFT,CLOCK,SHIFT),
           "drift": analyse(SHIFT,CLOCK,SHIFT@drift),
           "overall_last_phase": analyse(SHIFT,CLOCK,OMEGA*SHIFT),
           "variable_noncentral_commutator": analyse(
               SHIFT, np.diag([1., cmath.exp(1j*math.pi/3),cmath.exp(-1j*math.pi/3)]),
               SHIFT@drift)}
    out["mirror_Weyl"] = analyse(SHIFT, CLOCK.conj(), SHIFT)
    same(out["Weyl"]["source_B0_with_1985_thermal_phase"], 9/16)
    same(out["mirror_Weyl"]["source_B0_with_1985_thermal_phase"], 3/16)
    same(out["drift"]["singlet_return_given_fixed_0"], 25/36)
    same(out["Weyl"]["geometric_trace"], complex_pair(OMEGA.conjugate()))
    same(out["drift"]["observed_trace"], complex_pair(25/36*OMEGA.conjugate()))
    lo, hi = SETTINGS["example_measured_return_interval"]
    assert 0.5 < lo < hi < 1
    real_ceiling = math.sqrt(lo*(1-lo))
    im_floor = (abs(out["drift"]["observed_trace"][1])
                -2*SETTINGS["example_quadrature_probability_absolute_error"])
    assert im_floor > real_ceiling
    return {"circuits": out, "actual_two_birth_BC_00_01_10_11": second_generation(),
            "unknown_visits_without_clean_auxiliary": 3,
            "unknown_visits_with_auxiliary_return": 5,
            "rank_one_herald_three_independent_equal_triplets": number(1/27),
            "example_real_trace_ceiling": number(real_ceiling),
            "example_observed_imaginary_modulus_lower": number(im_floor),
            "example_exclusion_margin": number(im_floor-real_ceiling),
            "orthogonal_slot_record_Weyl_X0_Y0": [0.5,0.5]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = run()
    wire_data = json.dumps(result, indent=2)+"\n"
    destination = HERE/"results.json"
    if checking:
        if result != json.loads(destination.read_text(encoding="utf8")):
            raise SystemExit("results.json differs from recomputation")
        print("2188 OK", hashlib.sha256(wire_data.encode()).hexdigest()[:12])
    else:
        destination.write_text(wire_data, encoding="utf8")
