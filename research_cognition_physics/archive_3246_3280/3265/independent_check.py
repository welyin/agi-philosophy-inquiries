"""Magnetostatic Bragg spin readout plus Breit scattering with an extra Pauli term."""
import argparse
import json
from math import cos, pi, sin, sqrt
from pathlib import Path
import numpy as np

S = [np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1.,-1.])]
I = np.eye(2)
BETA = np.kron(S[2], I)
V = [np.kron(S[0],x) for x in S]
PSEUDO = -np.kron(S[1], I)
MAG = [np.kron(S[2],s) for s in S]
m=2*sin(pi/16)
r=.65


def rest_target(k):
    M=m+r*(1-cos(k))
    E=sqrt(M*M+sin(k)**2)
    c=sqrt((1+M/E)/2)
    s=sin(k)/(2*c*E)
    return E,M,np.concatenate((c*I,-s*S[2])),np.concatenate((c*I,s*S[2]))


def magnetic(k,mu):
    E,M,initial,final=rest_target(k)
    grating=final.conj().T@(V[0]+1j*mu*sin(2*k)*MAG[1])@initial
    value=sin(k)/E+mu*sin(2*k)*M/E
    np.testing.assert_allclose(grating,1j*value*S[1],atol=1e-13)
    scalar=final.conj().T@initial
    np.testing.assert_allclose(scalar,M/E*I,atol=1e-13)
    return value,M/E,sin(2*k)*M/E


def optical(q,mu,lam):
    E,_,initial,final=rest_target(q)
    omega=2*sin(q/2)
    middle=m*BETA
    denominators=[min(abs(E+w*omega-h*m) for h in (-1,1)) for w in (1,-1)]
    assert min(denominators)>.04
    # Absorb +q, emit -q. Both Fourier vertices change the matter momentum by +q.
    ports=[V[0]+1j*mu*sin(q)*MAG[1],V[1]-1j*mu*sin(q)*MAG[0]]
    greens=[np.linalg.inv((E+w*omega)*np.eye(4)-middle) for w in (1,-1)]
    kernel=[[final.conj().T@(ports[j]@greens[0]@ports[i]+ports[i]@greens[1]@ports[j]
                      +(r*BETA if i==j else 0))@initial for i in range(2)] for j in range(2)]
    contact=2*omega*sin(q)*final.conj().T@PSEUDO@initial
    slope=-2*omega*sin(q)**2/E
    np.testing.assert_allclose(contact,1j*slope*S[2],atol=2e-14)
    kernel[1][0]+=lam*contact
    d=np.trace(kernel[0][0]).real/2
    b=np.trace(S[2]@kernel[1][0]).imag/2
    np.testing.assert_allclose(kernel[1][0],1j*b*S[2],atol=2e-14)
    np.testing.assert_allclose(kernel[0][0],d*I,atol=2e-14)
    return {"parallel":float(d),"signed_crossed":float(b),
            "B_over_D":float(b/d),"contact_slope":float(slope),"minimum_virtual_gap":min(denominators)}


def interval_mu_at(k,g,width):
    offset,_,slope=magnetic(k,0)
    return [(g+sgn*width-offset)/slope for sgn in (-1,1)]


def quadratic_values(function,mu_interval):
    # Two magnetic insertions give an exact quadratic. Include any internal extremum.
    mid,pos,neg=[function(mu) for mu in (0,1,-1)]
    a,b=(pos+neg)/2-mid,(pos-neg)/2
    sample=list(mu_interval)
    if abs(a)>1e-15 and mu_interval[0] < -b/(2*a) < mu_interval[1]:
        sample.append(-b/(2*a))
    return [function(mu) for mu in sample]


def calculate():
    k=pi/8
    q=pi/3
    test=pi/4
    mu,lam=.35,.8
    ref=.7
    g,charge,slope=magnetic(k,mu)
    plus,minus=(ref*charge+g)**2,(ref*charge-g)**2
    reconstructed=(plus-minus)/(4*ref*charge)
    assert abs(reconstructed-g)<2e-15
    mu_range=interval_mu_at(k,reconstructed,.005)
    ports=optical(q,mu,lam)
    ratio=ports["B_over_D"]
    def lambda_from_ratio(mu,readout):
        known=optical(q,mu,0)
        return (readout*known["parallel"]-known["signed_crossed"])/known["contact_slope"]
    corners=[]
    for error in (-.005,.005):
        corners.extend(quadratic_values(lambda mu:lambda_from_ratio(mu,ratio+error),mu_range))
    lam_range=[min(corners),max(corners)]
    false_mu=(-g-magnetic(k,0)[0])/slope
    alternative=lambda_from_ratio(false_mu,ratio)
    false_response=optical(q,false_mu,alternative)
    assert np.isclose(false_response["B_over_D"],ratio)
    assert np.isclose(magnetic(k,false_mu)[0],-g)
    test_nom=optical(test,mu,lam)
    intercept=quadratic_values(lambda u:optical(test,u,0)["signed_crossed"],mu_range)
    test_range=[x+test_nom["contact_slope"]*y for x in intercept for y in lam_range]
    parallel=quadratic_values(lambda u:optical(test,u,0)["parallel"],mu_range)
    assert min(parallel)>0
    ratios=[b/d for b in test_range for d in parallel]
    return {"units":"same reduced vertex conventions as 3264-3265",
            "magnetic_calibration":{"k":k,"grating_wavenumber":2*k,"scalar_relative_quadrature":ref,
                "signed_amplitude":g,"slope_in_mu":slope,"reduced_spin_plus_minus_probabilities":[plus,minus],
                "mu_reconstructed":(reconstructed-magnetic(k,0)[0])/slope,
                "mu_box_from_amplitude_error_0.005":mu_range},
            "optical_calibration":{"q":q,"ports":ports,"lambda_injected":lam,
                "lambda_box_from_G_and_optical_ratio_errors_0.005":lam_range},
            "unsigned_magnetic_ambiguity":{"also_fits_signed_optical_ratio_at_q":q,
                "alternative_mu":false_mu,"alternative_lambda":alternative,
                "alternative_optical_parallel_at_q":false_response["parallel"]},
            "holdout":{"q":test,"ports":test_nom,"alternative_ports":optical(test,false_mu,alternative),
                "conservative_signed_crossed_prediction_box":[min(test_range),max(test_range)],
                "conservative_B_over_D_prediction_box":[min(ratios),max(ratios)],
                "signed_static_bragg":magnetic(test,mu)[0],
                "alternative_signed_static_bragg":magnetic(test,false_mu)[0]}}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(v) for v in value]
    return float(f"{value:.12g}") if isinstance(value,(float,np.floating)) else value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=clean(calculate())
    dest=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert values==json.loads(dest.read_text(encoding="utf-8"))
        print("3265 independent check passed")
    else:
        dest.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")

