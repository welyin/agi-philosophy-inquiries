"""Check the signed local charge response of one physical antisymmetric trimer."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True


def close(left, right):
    np.testing.assert_allclose(left, right, rtol=0, atol=2e-12)


def rounded(x):
    return round(float(x), 12) + 0.0


def pair(z):
    return [rounded(z.real), rounded(z.imag)]


def test_trimer(psi, values, angle):
    """Retain complex off-diagonal matrix entries in a common basis change."""
    eigen = np.asarray(values)
    fourier = np.exp(2j*np.pi*np.outer(np.arange(3),np.arange(3))/3)/np.sqrt(3)
    charge = (fourier * eigen) @ fourier.conj().T
    u = (fourier * np.exp(1j*angle*eigen)) @ fourier.conj().T
    ident = np.eye(3)
    tensor = lambda a,b,c: np.kron(np.kron(a,b),c)
    total = tensor(charge,ident,ident)+tensor(ident,charge,ident)+tensor(ident,ident,charge)
    close(total @ psi, sum(values)*psi)
    one = tensor(u,ident,ident)
    two = tensor(u,u,ident)
    all_three = tensor(u,u,u)
    s = np.vdot(psi,one@psi)
    d = np.vdot(psi,all_three@psi)
    c = np.vdot(psi,two@psi)
    close(all_three@psi,d*psi)
    close(s,np.trace(u)/3)
    close(d,np.linalg.det(u))
    close(c,d*s.conjugate())
    # The original pair code includes all three input columns. Test it as a map.
    embed = np.sqrt(3)*psi.reshape(9,3)
    close(embed.conj().T@embed,ident)
    close(np.kron(u,u)@embed, embed @ (d*u.conjugate()))
    close((np.kron(charge,ident)+np.kron(ident,charge))@embed,
          embed @ (sum(values)*ident-charge.T))
    # Two input atoms + store at 1, or a real free dual + store at 1+K.
    # All four empty/occupied rails are referenced to the same empty baseline.
    coupling = np.zeros((12,12), dtype=complex)
    coupling[:9,9:], coupling[9:,:9] = embed, embed.conj().T
    full_charge = np.zeros_like(coupling)
    full_charge[:9,:9] = np.kron(charge,ident)+np.kron(ident,charge)+np.eye(9)
    full_charge[9:,9:] = (1+sum(values))*ident-charge.T
    close(full_charge@coupling,coupling@full_charge)
    pulse = np.eye(12)-coupling@coupling-1j*coupling
    close(pulse.conj().T@pulse,np.eye(12))
    encoded = np.vstack((embed,np.zeros((3,3))))
    decoded = np.vstack((np.zeros((9,3)),-1j*ident))
    close(pulse@encoded,decoded)
    close(pulse.conj().T@decoded,encoded)
    double_single = np.vdot(psi,one@one@psi)
    close(double_single,3*s*s-2*d*s.conjugate())
    # Cayley-Hamilton gives the traced sequence, with no diagonalization of the fit.
    trace_history = [3, 3*s, 3*double_single]
    for n in range(3,8):
        new = 3*s*trace_history[-1]-3*d*s.conjugate()*trace_history[-2]+d*trace_history[-3]
        trace_history.append(new)
        close(new/3,np.vdot(psi,np.linalg.matrix_power(one,n)@psi))
    return {"one_arm_amplitude":pair(s),"one_arm_return":rounded(abs(s)**2),
            "all_three_amplitude":pair(d),"two_arms_amplitude":pair(c),
            "one_arm_two_pulses_amplitude":pair(double_single),
            "one_arm_two_pulses_return":rounded(abs(double_single)**2),
            "path_Y_plus":rounded((1+s.imag)/2),"charge_variance":rounded(np.var(eigen))}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    source=cfg["source"]
    ready=(Fraction(*source["first_root"])
           * Fraction(*source["other_roots"])**source["other_root_count"]
           * Fraction(*source["ordered_product_antisymmetric_projection"]))
    assert ready==Fraction(27,32768)
    original=runpy.run_path(str(HERE/cfg["upstream_trimer"]))
    psi=original["singlet"]().reshape(-1)
    close(psi.conj()@psi,1)
    pi=math.pi
    examples={}
    for name, values in cfg["models"].items():
        assert math.isclose(sum(values),cfg["meter"]["triple_charge_K"])
        phase=cfg["meter"]["primary_pulse_in_pi"] if name in ("uniform","one_whole_carrier") else cfg["meter"]["quadrature_pulse_in_pi"]
        row=test_trimer(psi,values,pi*phase)
        row["per_root_one_arm_return"]=rounded(float(ready)*row["one_arm_return"])
        row["per_root_two_pulses_return"]=rounded(float(ready)*row["one_arm_two_pulses_return"])
        examples[name]=row
    p=cfg["precision"]
    delta = p["trace_distance_of_ready_material"]+p["readout_absolute_error"]
    phase_error=p["scalar_test_angle_error_rad"]
    var_bound=pi**2*(1-p["example_true_minimum_return"])/(4*pi**2)
    assert pi*p["maximum_single_trit_spectral_width"]<=pi
    # A long single-pulse experiment also sees the modulus, hence may wrap.
    alias=test_trimer(psi,[1,0,0],2*pi)
    close(alias["one_arm_return"],1)
    assert examples["negative_phase_integer"]["one_arm_return"]==examples["positive_phase_integer"]["one_arm_return"]
    mixture = (examples["negative_phase_integer"]["one_arm_two_pulses_return"]
               +examples["positive_phase_integer"]["one_arm_two_pulses_return"])/2
    close(mixture,5/9)
    amp_error=8*p["complex_arm_amplitude_readout_error"]+2*p["determinant_amplitude_readout_error"]
    return {"round":2288,"same_root_readiness_fraction":str(ready),
            "models":examples, "integer_alias_return_at_two_pi":alias["one_arm_return"],
            "fixed_per_sample_equal_mixture_two_pulses":rounded(5/9),
            "incorrect_prediction_from_averaged_signed_trace":0,
            "finite_bounds":{"uniform_observed_return_lower":rounded(1-delta),
                              "whole_carrier_observed_return_upper":rounded((5-4*math.cos(phase_error))/9+delta),
                              "charge_variance_upper":rounded(var_bound),
                              "largest_abs_charge_deviation_upper":rounded(math.sqrt(2*var_bound)),
                              "two_pulse_probability_error_upper":rounded(min(1,2*amp_error))}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    raw=(json.dumps(calculate(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if check:
        if raw!=path.read_bytes():
            raise SystemExit("Trimer certificate differs")
    else:
        path.write_bytes(raw)
    print("2288",hashlib.sha256(raw).hexdigest()[:12])
