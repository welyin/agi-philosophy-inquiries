"""CPLEAR neutral holdout, KTeV unconstrained fit, and four-window harmonic audit."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def number(x):
    n = round(float(x), 12)
    return n if n else 0.


def polar(z):
    return [number(abs(z)), number(math.degrees(cmath.phase(z)))]


def phasor(amplitude, degrees):
    return cmath.rect(amplitude, math.radians(degrees))


def translated_points(dm, tau):
    # dm in 10^7 hbar/s and tau in ps. Amplitudes reported in units of 10^-3.
    charged = phasor(2.264+.091*(tau-89.34), 43.19+.300*(dm-530.1))
    neutral = phasor(2.47-.002*(dm-530.7)+.015*(tau-89.22),
                     42.0+.24*(dm-530.7)+.40*(tau-89.22))
    xi = complex(21.10, -17.20)*1e-4
    ratio = (1-2*xi)/(1+xi)
    pred = charged*ratio
    return {"clock_dm_1e7_tau_ps":[number(dm),number(tau)],
            "eta00_predicted_amplitude_1e3_and_degrees":polar(pred),
            "eta00_held_out_amplitude_1e3_and_degrees":polar(neutral),
            "held_minus_predicted_amplitude_1e3_and_degrees":
                [number(abs(neutral)-abs(pred)),number(math.degrees(cmath.phase(neutral/pred)))],
            "neutral_to_charged_ratio":polar(ratio),
            "distance_from_first_order_ratio":number(abs(ratio-(1-3*xi)))}


def integral(z,a,b):
    return (cmath.exp(-z*a)-cmath.exp(-z*b))/z


def time_matrix(windows, tau, long_ns, dm):
    r=tau/(long_ns*1000)
    d=tau*dm*1e-5
    rows=[]
    for a,b in windows:
        wave=integral((1+r)/2-1j*d,a,b)
        rows.append([integral(1,a,b).real,integral(r,a,b).real,2*wave.real,2*wave.imag])
    return np.array(rows)


def read(X, eta, c, gain, a=.5, b=.5):
    assert abs(c)**2 <= a*b
    harmonic=c*eta
    coeff=gain*np.array([a,b*abs(eta)**2,harmonic.real,harmonic.imag])
    yields=X@coeff
    assert min(yields)>0
    recovered=np.linalg.solve(X,yields)
    np.testing.assert_allclose(recovered,coeff,rtol=1e-8,atol=1e-14)
    return complex(recovered[2],recovered[3])/recovered[0],yields


def calculate():
    nominal=translated_points(530.1,89.34)
    ratio=phasor(*nominal["neutral_to_charged_ratio"])
    eta_c=phasor(.002264,43.19)
    eta_n=eta_c*ratio
    windows=[(1,3),(3,5),(5,7),(7,9)]
    x=time_matrix(windows,89.34,51.7,530.1)
    h=[]
    for c in [phasor(.36,19),phasor(.19,-113)]:
        first,_=read(x,eta_c,c,1.7)
        other,_=read(x,eta_n,c,.55)
        h.append([first,other])
        np.testing.assert_allclose(other/first,ratio,atol=1e-11)
    assert abs(np.linalg.det(h)) < 1e-16
    # A momentum-selective phase before both channels; different channel
    # acceptances pick different incoming classes even at the same nominal tag.
    mismatch=phasor(1,30)
    bad=[]
    for c in [phasor(.36,19),phasor(.19,-113)]:
        zc,_=read(x,eta_c,c,1.7)
        zn,obs=read(x,eta_n,c*mismatch,.55)
        _,same=read(x,eta_n*mismatch,c,.55)
        np.testing.assert_allclose(obs,same,atol=1e-14)
        bad.append([zc,zn])
    assert abs(np.linalg.det(bad))<1e-16
    inv=np.linalg.inv(x)
    # For a normalized unit-flavour preparation in the eigenmode coefficient
    # basis a=b=c=1/2 and gain=1, before detector and lifetime normalization.
    # Resolve the sign of the sine quadrature by bounding arbitrary count offsets.
    wave=.5*eta_n
    noise=abs(wave.imag)/np.abs(inv[3,:]).sum()
    return {"common_CPLEAR_charged_clocks":nominal,
            "common_KTeV_free_fit_clocks":translated_points(527.97,89.589),
            "printed_phase_prediction_degrees":number(43.19+.30),
            "neutral_phase_gap_from_printed_prediction_at_charged_clock":number(41.904-43.49),
            "KTeV_Re_Im_correlation":-.465,
            "four_windows_t_over_tau_S":windows,
            "window_matrix_singular_values":list(map(number,np.linalg.svd(x,compute_uv=False))),
            "sine_readout_weights":list(map(number,inv[3,:])),
            "per_window_unit_yield_abs_error_strict_threshold_for_positive_sine":number(noise),
            "matched_mixed_beams_recover_ratio":polar(h[0][1]/h[0][0]),
            "mismatched_material_mimics_ratio":polar(bad[0][1]/bad[0][0])}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    # JSON normalizes tuple window boundaries to lists.
    body=json.dumps(calculate(),ensure_ascii=False,indent=2)+"\n"
    output=HERE/"independent_results.json"
    if args.check:
        assert json.loads(body)==json.loads(output.read_bytes())
    else:
        output.write_text(body,encoding="utf8")
    print("2028 independent",hashlib.sha256(body.encode()).hexdigest()[:12])
