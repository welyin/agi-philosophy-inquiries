"""Duality, conducting boundary, coherent-state entropy and same-shot recoil checks."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def stress(e, b):
    energy = (e @ e + b @ b) / 2
    tensor = np.empty((4, 4))
    tensor[0, 0] = energy
    tensor[1:, 0] = tensor[0, 1:] = np.cross(e, b)
    tensor[1:, 1:] = energy * np.eye(3) - np.outer(e, e) - np.outer(b, b)
    return tensor


def conductor_pressure(e, b):
    return 2 * (b[0]**2 + b[1]**2 - e[2]**2)


def check_fields():
    k1 = np.array([np.sqrt(3) / 2, 0., .5])
    k2 = np.array([0., .6, .8])
    e1 = np.array([0., 1., 0.])
    e2 = np.array([-1., 0., 0.])
    e, b = e1 + e2, np.cross(k1, e1) + np.cross(k2, e2)
    q = np.sqrt(2)
    ep, bp, em, bm = (e+b)/q, (b-e)/q, (e-b)/q, (b+e)/q
    delta = conductor_pressure(ep, bp) - conductor_pressure(em, bm)
    assert np.allclose(stress(ep, bp), stress(em, bm))
    assert np.isclose(delta, -4*e@b)
    for j in range(1, 13):
        f = np.array([.7, .03 * j, -.2])
        h = np.array([-.09 * j, .2, .18])
        a, c = 1.2, -.1 * j
        assert np.allclose(stress(a*f+c*h, a*h-c*f), (a*a+c*c)*stress(f, h))
    return round(float(e@b), 8), round(float(delta), 8)


def entropy(probabilities):
    return -sum(p * math.log(p) for p in probabilities if p > 1e-14)


def coherent_entropy(signs, per_mode):
    gram = np.array([[math.exp(-.5*per_mode*sum((x-y)**2 for x,y in zip(s,t)))
                      for t in signs] for s in signs]) / len(signs)
    return entropy(np.linalg.eigvalsh(gram))


def mark_statistics(reflect, absorb, transmit, mu, fraction):
    # A photon in the admitted window has one exclusive exit. Unaccepted launches
    # have zero measured recoil. The survivor reaches the selected analyzer.
    paths = []
    for encounter in range(3):
        entrance = fraction * reflect**encounter
        earlier = [2.] * encounter
        later = [0.] * (2 - encounter)
        paths.extend([(entrance * absorb, earlier + [1.] + later, 0),
                      (entrance * transmit, earlier + [0.] + later, 0)])
    paths.extend([(fraction * reflect**3, [2., 2., 2.], 1),
                  (1-fraction, [0., 0., 0.], 0)])
    assert abs(sum(row[0] for row in paths) - 1) < 1e-12
    recoil = [mu * sum(p * j[k] for p,j,_ in paths) for k in range(3)]
    covariance_if_dark = [mu * sum(p * j[k] * arrived for p,j,arrived in paths)
                          for k in range(3)]
    assert np.allclose(recoil, [mu*fraction*reflect**k*(2*reflect+absorb) for k in range(3)])
    eta = fraction * reflect**3
    assert np.allclose(covariance_if_dark, 2*mu*eta)
    return eta, recoil, covariance_if_dark, paths


def finite_source_holdout(paths, single_recoils, eta):
    # Enumerate emitted photons before reading flags. Includes the entire zero/three ensemble.
    rows = {}
    j = np.array(single_recoils) / 2
    for name, number_law in {"exactly_one":{1:1.}, "zero_or_three":{0:2/3,3:1/3}}.items():
        ej = np.zeros(3)
        en = 0.
        ejn = np.zeros(3)
        for n, weight in number_law.items():
            for draws in itertools.product(paths,repeat=n):
                prob = weight * math.prod(x[0] for x in draws)
                hit = sum(x[2] for x in draws)
                recoil = sum((np.asarray(x[1]) for x in draws), start=np.zeros(3))/2
                ej += prob * recoil
                en += prob * hit / 2
                ejn += prob * recoil * hit / 2
        covariance = ejn - ej*en
        variance = sum(weight*(n-1)**2 for n,weight in number_law.items())
        assert np.allclose(covariance, eta*(1+(variance-1)*j)/2)
        slope = (covariance[0]-covariance[1])/(j[0]-j[1])
        intercept = covariance[0]-slope*j[0]
        assert abs(intercept-eta/2)<2e-13
        assert abs(intercept+slope*j[2]-covariance[2])<2e-13
        rows[name]={"N_variance":summarize(variance),
                    "three_covariances_over_twice_mean_normal_momentum":list(map(summarize,covariance)),
                    "intercept_fitted_on_first_two":summarize(intercept),
                    "third_visit_held_out":summarize(intercept+slope*j[2])}
    return rows


def summarize(number):
    return round(float(number), 12)


def compute():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    mirrors = json.loads((HERE/cfg["mirror_inputs"]).read_bytes())
    assert (HERE/cfg["symbol_parent"]).is_file()
    product, delta = check_fields()
    mu = 2*cfg["mean_photons_per_polarization"]
    shared = [(1,1),(-1,-1)]
    independent = shared + [(1,-1),(-1,1)]
    rows = []
    for fraction in cfg["example_admitted_number_fractions"]:
        eta, impulse, covariance, paths = mark_statistics(mirrors["common_reflectance"],
                                                    mirrors["common_absorptance"],
                                                    mirrors["common_transmittance"], mu, fraction)
        lam = mu * eta
        e_shared = coherent_entropy(shared, lam/2)
        e_independent = coherent_entropy(independent, lam/2)
        c = math.exp(-lam)
        binary = lambda t: entropy([(1+t)/2, (1-t)/2])
        assert abs(e_shared-binary(c*c)) < 1e-12
        assert abs(e_independent-2*binary(c)) < 1e-12
        click = -math.expm1(-lam)
        poisson = [math.exp(-lam) * lam**n / math.factorial(n) for n in range(35)]
        direct = sum(poisson[1:]) * math.log(2)
        assert abs(direct - click*math.log(2)) < 1e-14
        assert abs(sum(n*p for n,p in enumerate(poisson))*(1-click) - lam*math.exp(-lam)) < 1e-14
        rows.append({
            "admitted_number_fraction": fraction, "mean_survivors_per_launch": summarize(lam),
            "mean_recoil_each_visit_over_mean_admitted_normal_photon_momentum": list(map(summarize,impulse)),
            "mean_two_ports_shared": [summarize(lam),0],
            "mean_two_ports_independent": [summarize(lam/2),summarize(lam/2)],
            "dark_click_probability_independent": summarize(click/2),
            "independent_cov_recoil_dark_count_over_twice_mean_normal_momentum": summarize(covariance[0]/4),
            "independent_cov_recoil_dark_click_same_units": summarize(lam*math.exp(-lam)/2),
            "independent_relative_bit_information_from_dead_or_port_nats": summarize(direct),
            "phase_referenced_two_mode_entropy_shared_nats": summarize(e_shared),
            "phase_referenced_two_mode_entropy_independent_nats": summarize(e_independent),
            "phase_referenced_entropy_gap_nats": summarize(e_independent-e_shared),
            "unit_mean_capped_sources": finite_source_holdout(paths, np.array(impulse)/mu, eta)
        })
    return {"round":2451, "units":"c=epsilon0=1 in local PEC check",
            "incident_e_dot_cB_example":product, "PEC_local_pressure_difference":delta,
            "pure_helicity_one_photon_axis_trace_distance":0, "rows":rows}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options=parser.parse_args()
    data=(json.dumps(compute(),ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    out=HERE/"results.json"
    if options.check or out.exists():
        assert out.read_bytes()==data
    else:
        with out.open("xb") as f:
            f.write(data)
    print("2451 primary",hashlib.sha256(data).hexdigest()[:12])
