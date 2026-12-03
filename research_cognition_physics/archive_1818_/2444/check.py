"""Compare two independent perturbations and reconstruct a scaling gas from two face strains."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
cfg = json.loads((here/"inputs.json").read_bytes())
leg = cfg["leg_exchange_K"]
coefs = cfg["axis_coefficients_in_1e_minus_5"]
one_a = np.array(coefs["a"])
one_b = np.array(coefs["b"])
one_c = np.array(coefs["c*"])


def face_row(first, second):
    rung, along = first + second
    return np.array([-(rung + 2*along), along])*1.e-5


matrix = np.vstack([face_row(one_a,one_c), face_row(one_b,one_c)])


def quadratic(temperature, mu, size=4096):
    # dk/pi on k>=0 for one one-dimensional branch; use a fixed physical k mesh.
    bound = 7.
    k = (np.arange(size) + .5) * bound/size
    eps = leg * k**2 / 2
    x = (eps-mu)/temperature
    occupation = np.exp(-np.logaddexp(0.,x))
    variance = occupation*(1-occupation)
    spacing = bound/(size*np.pi)
    number = spacing * occupation.sum()
    kinetic = spacing * (eps @ occupation)
    entropy = spacing * (np.logaddexp(0.,-x)+x*occupation).sum()
    omega = -temperature * spacing * np.logaddexp(0.,-x).sum()
    area = matrix @ np.array([number, kinetic/leg])
    moments = np.array([spacing*np.dot(variance,(eps-mu)**i) for i in range(3)])
    return number, kinetic, entropy, omega, area, moments


def number(x):
    return round(float(x),12) + 0.


def compute():
    assert np.isclose(np.linalg.det(matrix)*1e10,160.65)
    all_states=[]
    for temp in cfg["test_temperatures_K"]:
        for y in cfg["scaling_coordinates"]:
            mu = y*temp
            n,u,s,om,face,moments = quadratic(temp,mu)
            finer = quadratic(temp,mu,8192)
            assert np.allclose(finer[:4],(n,u,s,om),atol=3e-14)
            assert abs(om+2*u)<1.e-13 and abs((3*u-mu*n)/temp-s)<1.e-13
            recovered = np.linalg.solve(matrix,face)
            secondary = (3*leg*recovered[1]-mu*recovered[0])/temp
            assert np.isclose(secondary,s)
            all_states.append(dict(temperature_K=temp, mu_over_T=y,
                                   singular_area_strains=face.round(13).tolist(),
                                   occupation_per_rung=number(n), kinetic_K_per_rung=number(u),
                                   entropy_kB_per_rung=number(s), two_face_entropy=number(secondary)))
    # Differential falsification in the leading number-like area component,
    # and the correction from the explicitly retained kinetic strain.
    temp,mu=cfg["single_area_test_point"]
    step=1.e-5
    dt=[quadratic(temp+step,mu),quadratic(temp-step,mu)]
    dm=[quadratic(temp,mu+step),quadratic(temp,mu-step)]
    def diff(rows,key):
        return (rows[0][key]-rows[1][key])/(2*step)
    sT,sm=diff(dt,2),diff(dm,2)
    nT,nm=diff(dt,0),diff(dm,0)
    ratio=(sm/nm)/(sT/nT)
    moments=quadratic(temp,mu)[5]
    expected=moments[1]**2/(moments[0]*moments[2])
    assert np.isclose(expected,ratio,atol=1.e-9) and 0<ratio<1
    c0=moments[2]/(moments[1]*temp)
    c1=moments[1]/(moments[0]*temp)
    finite_face_ratio=(sm/diff(dm,4))/(sT/diff(dt,4))
    coeff=np.linalg.inv(matrix)
    # For error propagation, both area errors in each run are bounded by the same epsilon.
    sensitivity=(np.array([-mu,3*leg])/temp)@coeff
    return dict(round=2444, two_face_matrix_in_1e_minus5=(matrix*1e5).round(9).tolist(),
                determinant_scaled=number(np.linalg.det(matrix)*1e10),
                singular_values_in_1e_minus5=(np.linalg.svd(matrix,compute_uv=False)*1e5).round(10).tolist(),
                ab_leading_amplitude_in_1e_minus5=number(-face_row(one_a,one_b)[0]*1e5),
                entropy_per_extra_excitation_temperature_axis=number(c0),
                entropy_per_extra_excitation_field_axis=number(c1),
                scaling_field_over_thermal_ratio=number(expected),
                retained_mass_derivative_ratios_at_test_temperature=finite_face_ratio.round(9).tolist(),
                absolute_entropy_uncertainty_for_each_face_1e_minus8=number(np.abs(sensitivity).sum()*1.e-8),
                synthetic_scaling_gas_states=all_states)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(compute(),ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    dest=here/"results.json"
    if args.check or dest.exists():
        assert dest.read_bytes()==raw
    else:
        with dest.open("xb") as stream:
            stream.write(raw)
    print("2444 primary",hashlib.sha256(raw).hexdigest()[:12])

