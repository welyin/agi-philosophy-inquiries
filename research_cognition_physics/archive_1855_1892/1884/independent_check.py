"""Different subensembles can imprint different neutral phases on the same loaded controls."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def commutator(u, v):
    return (v @ u).conj().T @ (u @ v)


def z_rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=complex)


def calculate():
    # Two colour trits with independently supplied maximally entangled partners.
    # Tracing the partners leaves I/9. The same neutral qubit starts in |0>.
    half_turn = np.diag([1,-1,-1]).astype(complex)
    flip = np.array([[0,1],[1,0]], dtype=complex)
    eye3 = np.eye(3, dtype=complex)
    entries = []
    theta = math.acos(.8)
    for angle, signed_theta in [(0., theta), (np.pi/2, -theta)]:
        u, v = z_rotation(angle), half_turn
        neutral_u = np.diag(np.exp(.5j*np.array([-signed_theta,signed_theta])))
        neutral_v = flip
        z = commutator(neutral_u,neutral_v)[0,0]
        y = np.trace(commutator(u,v))/3
        def measured(split):
            op_u = np.kron(np.kron(u,eye3),neutral_u)
            colour_v = np.kron(eye3,v) if split else np.kron(v,eye3)
            op_v = np.kron(colour_v,neutral_v)
            full = commutator(op_u, op_v)
            return full[::2,::2].trace()/9
        assert np.allclose([measured(False),measured(True)], [y*z,z])
        entries.append((y,z))
    b = sum(z for y,z in entries)/2
    m = sum(y*z for y,z in entries)/2
    assert np.allclose(b,.8)
    assert np.isclose(abs((m/b).imag),.5)
    sharp = (2/3)*math.sqrt(1-abs(b)**2)
    assert np.isclose(abs((m*b.conjugate()/abs(b)).imag), sharp)
    # A central example on the actual colour and a competing switch-sensitive instrument.
    shift = np.roll(eye3,1,axis=0)
    clock = np.diag(np.exp(2j*np.pi*np.arange(3)/3))
    omega = np.trace(commutator(clock,shift))/3
    assert np.allclose(commutator(clock,shift), omega*eye3)
    signal = abs((b*omega).imag)
    assert signal > sharp
    neutral_same_only = np.trace(commutator(clock,shift))/3
    neutral_split_only = np.trace(commutator(clock,eye3))/3
    assert np.allclose([neutral_same_only,neutral_split_only],[omega,1])
    eps_same, eps_split = .015,.015
    # Cross-product form is independent of the external path phase.
    distance = abs((b.conjugate()*(b*omega)).imag)
    cross_error = eps_same + eps_split + eps_same*eps_split
    low_b, high_b = abs(b)-eps_split, abs(b)+eps_split
    stationary = 1/math.sqrt(2)
    upper_arg = min(high_b,max(low_b,stationary))
    upper_null = (2/3)*upper_arg*math.sqrt(1-upper_arg**2)
    assert distance-cross_error > upper_null
    return {
        "real_colour_commutator_normalized_traces": [round(float(y.real),12) for y,z in entries],
        "split_loaded_amplitude": round(float(b.real),12),
        "stationary_hidden_example_abs_apparent_imaginary_after_division": round(float(abs((m/b).imag)),12),
        "unscaled_false_signal_bound_saturated": round(float(sharp),12),
        "central_colour_unscaled_signal_with_same_visibility": round(float(signal),12),
        "central_colour_critical_split_visibility_strict": round(4/math.sqrt(43),12),
        "assumed_two_complex_read_errors": [eps_same,eps_split],
        "illustrative_cross_product_lower_signal": round(float(distance-cross_error),12),
        "cross_product_upper_null_at_same_error": round(float(upper_null),12),
        "setting_dependent_neutral_only_reproduces_central_and_unit_amplitudes": True
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    path = HERE/"independent_results.json"
    if args.check:
        if result != json.loads(path.read_bytes()):
            raise SystemExit("Registered material sectors differ")
        print("1884 independent verified",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
