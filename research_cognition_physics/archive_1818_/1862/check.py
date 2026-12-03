"""Check angle-resolved counts, polarization and finite-radius Maxwell stress."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(3)


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def dipole(rho, n):
    return 1.5 * (1 - n @ rho.real @ n)


def frame(n):
    seed = I[np.argmin(abs(n))]
    a = seed - n * (n @ seed)
    a = a / np.linalg.norm(a)
    return a, np.cross(n, a)


def cap(rho, n, lower):
    a, b = frame(n)
    roots, weights = np.polynomial.legendre.leggauss(8)
    total = np.zeros(2)
    for root, weight in zip(roots, weights):
        u = (1 - lower) * root / 2 + (1 + lower) / 2
        for j in range(16):
            phi = 2 * np.pi * j / 16
            direction = u * n + np.sqrt(1 - u * u) * (a * np.cos(phi) + b * np.sin(phi))
            v, w = frame(direction)
            p, m = (v + 1j * w) / np.sqrt(2), (v - 1j * w) / np.sqrt(2)
            signed = np.vdot(p, rho @ p) - np.vdot(m, rho @ m)
            total += weight * (1 - lower) / 64 * np.array([dipole(rho, direction), 1.5 * signed.real])
    return total


def flux_stress(rho, n, a):
    proj = np.outer(n, n)
    electric = (1 + 1j * a - a**2) * (I - proj) + 2 * (a**2 - 1j * a) * proj
    magnetic = (1 + 1j * a) * np.cross(n[:, None], I, axisa=0, axisb=0, axisc=0)
    field = electric @ rho @ electric.conj().T + magnetic @ rho @ magnetic.conj().T
    cross = electric @ rho @ magnetic.conj().T
    flux = np.array([cross[1, 2]-cross[2, 1], cross[2, 0]-cross[0, 2], cross[0, 1]-cross[1, 0]]).real
    density = np.trace(field).real / 2
    return 1.5 * density, 1.5 * flux, 1.5 * (density * I - field.real)


def spin_gram(delta):
    s = np.array([0, 1, -1, 0]) / np.sqrt(2)
    pauli = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    columns = []
    for sigma in pauli:
        mat = (delta[0] * np.kron(sigma, np.eye(2)) + delta[1] * np.kron(np.eye(2), sigma)) / 4
        columns.append(mat @ s)
    out = np.stack(columns, axis=1)
    assert np.max(abs(s @ out)) < 1e-14
    return out.conj().T @ out


def compute():
    data = read("inputs.json")
    paid = read(data["payment_results"])
    fixture = read(data["fixtures"])
    points = np.array(read(data["radar"])["survey_vertices"], dtype=float)
    axes = points[1:] - points[0]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    assert np.allclose(axes, I)
    x, y, z = axes
    n = np.array(read(data["holdout"])["withheld_axis"])
    c, h = data["oblique_cap_cosine"], data["polar_cap_cosine"]
    source = paid["source"]
    probabilities = [1, source["P_paid_X_per_four_four"], source["P_paid_X_per_original_parent_trial"]]
    symmetric = I / 3
    cross = (np.outer(x, y) + np.outer(y, x)) / 6
    oblique = {}
    circular = {}
    for side in (1, -1):
        test = symmetric + side * cross
        assert np.min(np.linalg.eigvalsh(test)) >= 0 and np.allclose(np.diag(test), 1/3)
        p = cap(test, n, c)[0]
        assert np.isclose(p, (1-c)/2 * (1 + c*(1+c)/2 * (dipole(test,n)-1)))
        oblique[str(side)] = {"ray_relative_intensity": dipole(test,n), "cap_per_paid_44_all": [p*f for f in probabilities]}
        v = (x + side * 1j*y) / np.sqrt(2)
        rho = (2*np.outer(v,v.conj()) + np.outer(z,z))/3
        assert np.allclose(rho.real, symmetric)
        cap_count, cap_signed = cap(rho,z,h)
        assert np.isclose(cap_signed,side*(1-h*h)/4)
        states = {}
        for kr in data["wave_radii_in_inverse_wavenumber"]:
            a = 1/kr
            density, flux, stress = flux_stress(rho, x, a)
            assert np.isclose(density, 1+a*a+1.5*a**4)
            assert np.allclose(flux, [1,side*(a+a**3),0])
            assert np.allclose(np.diag(stress), [1-a*a-.5*a**4, a*a+a**4, a*a+a**4])
            assert np.isclose(stress[0,1],side*a)
            states[str(kr)] = {"u":density,"radial_flux":flux[0],"azimuthal_flux":flux[1],"radial_pressure":stress[0,0],"tangential_pressure":stress[1,1],"azimuthal_shear":stress[0,1]}
        circular[str(side)] = {"polar_cap_count":cap_count,"signed_cap_per_paid_44_all":[cap_signed*f for f in probabilities],"local_stress_over_radial_flux":states}
    north_by_axis = [cap(np.outer(v,v),z,h)[0] for v in axes]
    assert np.isclose(np.mean(north_by_axis),(1-h)/2)
    g = spin_gram([3,1])
    assert np.allclose(g,I/4) and np.allclose(spin_gram([3,3]),0)
    error = data["bin_absolute_error"]
    shots = math.ceil(math.log(2*data["independent_bins"]/data["tail_probability"])/(2*error**2))
    local_mass_length = source["single_X_energy"] * fixture["new_static_fixture"]["geometry_length_per_KG_energy"]
    inner_radius = fixture["radii"]["inner"]
    return {"oblique":oblique,"opposite_spin":circular,"locked_classical_axis":{"north_cap_per_axis":north_by_axis,"limiting_frequency_variance":np.var(north_by_axis)},"independent_paid_events_for_fixed_bin_error":shots,"pure_one_spatial_vector_minimax_relative_error":.5,"one_photon_inner_radius_min_L0_over_planck_length":{str(kr):math.sqrt(kr/(inner_radius*local_mass_length)) for kr in data["wave_radii_in_inverse_wavenumber"]},"inner_proper_mass_length":local_mass_length,"outer_proper_mass_length":paid["active_branch"]["outer_proper_mass_gain"],"M1_transition_gram_diag_for_delta_gamma_3_1":np.diag(g).real.tolist()}


def rounded(obj):
    if isinstance(obj, dict):
        return {k:rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return float(f"{obj:.11g}")
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(compute())
    blob = (json.dumps(result,indent=2,ensure_ascii=False)+"\n").encode("utf-8")
    path = HERE / "results.json"
    if args.check:
        if result != read("results.json"):
            raise SystemExit("stored result differs")
    else:
        path.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest()[:12])
