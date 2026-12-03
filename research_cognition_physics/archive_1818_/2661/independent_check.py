"""Crossed physical ports distinguish onsite frames with identical scalar-link spectra."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).resolve().with_name("independent_results.json")


def matrix(angle, weights=(1., 1.)):
    base = np.diag([1., 5.])
    rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    onsite = [base, rotate @ base @ rotate.T, base]
    dynamical = np.zeros((6,6))
    for j, block in enumerate(onsite):
        dynamical[2*j:2*j+2,2*j:2*j+2] = block
    for j, weight in enumerate(weights):
        incidence = np.zeros(3)
        incidence[j:j+2] = [1., -1.]
        dynamical += np.kron(weight*np.outer(incidence,incidence),np.eye(2))
    return dynamical, onsite


def antipodal_ports(z, angle_sign):
    # Exact Schur calculation for w=1 and theta=+/- pi/4.
    a, b = 2-z, 6-z
    s11, s22 = 5-z-2/a, 5-z-2/b
    offdiag = -2*angle_sign
    det = s11*s22 - offdiag**2
    return s22/(a*a*det), -offdiag/(a*b*det)


def registered_five_site_ports():
    # Transversely uniform drive on both six-cell periodic rings nulls either shared
    # transverse stiffness everywhere; the original five free longitudinal sites remain.
    bare = np.diag([1.,4.])
    spring = np.diag([1.,2.,2.,2.,1.])+np.diag([-1.]*4,1)+np.diag([-1.]*4,-1)
    reference = np.kron(spring,np.eye(2))+np.kron(np.eye(5),bare)
    left = (Fraction(1,5),Fraction(1,29))
    diag1,diag2 = Fraction(37,10),Fraction(241,58)
    offdiag = -Fraction(3,2)
    determinant = diag1*diag2-offdiag**2
    along = left[0]**2*diag2/determinant
    crossed = -left[0]*left[1]*offdiag/determinant
    assert (along,crossed,crossed/along) == (Fraction(241,19030),Fraction(3,3806),Fraction(15,241))
    signs = []
    for sign in (1,-1):
        h = reference.copy()
        rotated = np.array([[2.5, -sign*1.5],[-sign*1.5,2.5]])
        h[4:6,4:6] += rotated-bare
        dc = np.linalg.solve(h,np.eye(10))
        assert np.allclose(dc[[8,9],0],[float(along),sign*float(crossed)])
        signs.append(dc[[8,9],0].tolist())
    eps = Fraction(1,10000)
    lower = crossed-3*eps/(1-eps)-eps
    assert lower > Fraction(38,100000)
    return dict(model="five free-x sites, original two six-site periodic transverse rings at k=0",
                onsite=[1,4],longitudinal=str(along),crossed_plus=str(crossed),
                crossed_to_longitudinal_plus=str(crossed/along),measured=signs,
                tolerated_each_error=float(eps), guaranteed_signed_magnitude=float(lower))


def run():
    angles = [np.pi/4, -np.pi/4]
    systems = [matrix(a) for a in angles]
    hp, hm = [x[0] for x in systems]
    lab_reflection = np.diag([1., -1.]*3)
    assert np.allclose(hm, lab_reflection @ hp @ lab_reflection)
    assert np.allclose(np.linalg.eigvalsh(hp), np.linalg.eigvalsh(hm))
    assert min(np.linalg.eigvalsh(hp)) >= 1-1.e-14
    for _, onsite in systems:
        for block in onsite:
            assert np.allclose(np.linalg.eigvalsh(block), [1.,5.])
    tests = []
    for z in [Fraction(0), Fraction(1,4), Fraction(1,2)]:
        branches = []
        for sign,(h,_) in zip([1,-1],systems):
            direct = np.linalg.solve(h-float(z)*np.eye(6),np.eye(6))
            along, crossed = antipodal_ports(z,sign)
            assert np.allclose(direct[[4,5],0], [float(along),float(crossed)])
            assert np.allclose(direct,direct.T)
            branches.append(dict(along=str(along),crossed=str(crossed),ratio=str(crossed/along)))
        tests.append(dict(omega_squared=str(z),ports=branches))
    assert tests[0]['ports'][0]['crossed'] == '1/88'
    assert tests[0]['ports'][0]['ratio'] == '1/7'
    # The mere local onsite frequencies do not detect the twist. Conversely all same-lab-
    # polarization measurements in the two mirror trials remain equal over the whole spectrum.
    same = np.equal.outer(np.arange(6)%2,np.arange(6)%2)
    inverse = []
    for z in [-0.4,0.25,0.72,7.3,11.4]:
        rp, rm = [np.linalg.inv(h-z*np.eye(6)) for h in (hp,hm)]
        assert np.allclose(rp[same],rm[same])
        assert np.allclose(rp[~same],-rm[~same])
        inverse.append(rp[5,0])
    # Independent variable-shear link test also preserves the parity ambiguity.
    modulated = [matrix(a,(1.25,0.75))[0] for a in angles]
    assert np.allclose(modulated[1], lab_reflection @ modulated[0] @ lab_reflection)
    driven = np.linalg.solve(modulated[0]-0.25*np.eye(6),np.eye(6))
    assert abs(driven[5,0]) > 0.01
    flat = matrix(0.)[0]
    for z in (0.,0.25,0.5):
        control = np.linalg.inv(flat-z*np.eye(6))
        assert np.max(np.abs(control[~same])) < 1.e-14
    # Static error upper bound under independent force/detector alignment and spring errors.
    d = Fraction(1,1000)
    error = d/(1-d)+2*d/(1-d)+d
    guarantee = Fraction(1,88)-error
    assert guarantee > Fraction(7,1000)
    return dict(round=2661,original_five_site=registered_five_site_ports(),
                onsite_eigenvalues=[1,5], edge_weights=[1,1],
                signed_tilt_degrees=[45,-45], shared_network_frequencies_squared=np.linalg.eigvalsh(hp).tolist(),
                exact_end_port_cases=tests, off_shell_signed_cross_responses=inverse,
                unequal_common_link_crossed_at_w2_1_4=driven[5,0],
                static_total_error_upper=float(error), guaranteed_signed_signal_magnitude=float(guarantee))


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):
        return [clean(x) for x in value]
    if isinstance(value,(np.floating,float)):
        return float(f"{value:.10g}")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    body = clean(run())
    payload = json.dumps(body,indent=2)+"\n"
    if args.check:
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != body:
            raise SystemExit("stored independent result differs")
    else:
        OUTPUT.write_text(payload,encoding="utf-8")
    print("2661 independent PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
