"""Ground-state loading of the interferometer port, at fixed mean pump number."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def dispersion(k, theta):
    return 2 * (np.cos(theta) * np.sin(k) - np.sin(theta) * np.sin(3*k))


def endpoint(y, sign):
    return y**0.25 * (1 + sign*np.sqrt(y)) / 2


def sea_scale(order, theta):
    x, weights = np.polynomial.legendre.leggauss(order)
    r, w = (x+1)/2, weights/2
    u = r[:, None, None]
    k = [u, u*r[None, :, None], u*r[None, None, :]]
    energy = np.sqrt(sum(dispersion(v*np.pi/2, theta)**2 for v in k))
    measure = 3*u**2*w[:, None, None]*w[None, :, None]*w[None, None, :]
    return float(2*np.sum(measure*energy))


def momenta(length):
    return 2*np.pi*(np.arange(length)+0.5)/length


def kernel(length, theta, pump):
    f = dispersion(momenta(length), theta)
    x, y, z = np.ix_(f, f, f)
    e = np.sqrt(x*x + y*y + z*z)
    shifted = np.roll(e, -1, axis=2)
    shift_f = np.roll(f, -1)
    sea = float(np.mean(((shift_f-z)**2-(shifted-e)**2)/(e+shifted)))
    a = float(2*np.mean(e))
    old = sea + 4*pump*np.sin(np.pi/length)**2
    return dict(length=length, sea_scale=a, original_total=old,
                replacement_total=old-a/8, rotor_matched_total=old,
                added_bright_copy_fraction_limit=(old/(a/8-sea) if a/8>sea else None))


def filled_energy(y, transverse, theta, sign):
    # Axial texture conserves both transverse momenta. A constant Clifford rotation
    # for each transverse pair aligns its vector with sigma_z. The axial part is sigma_x.
    length = len(y)
    kz = momenta(length)
    fourier = np.exp(1j*np.outer(np.arange(length), kz))/np.sqrt(length)
    axial = (fourier*dispersion(kz, theta)) @ fourier.conj().T
    s = endpoint(y, sign)
    axial = s[:, None]*axial*s[None, :]
    px = dispersion(momenta(transverse), theta)
    radial = np.sqrt(px[:, None]**2+px[None, :]**2)
    # Equal transverse blocks are identified up to floating-point symmetry.
    vals, mult = np.unique(np.round(radial, 14), return_counts=True)
    occupied = 0.0
    for p, count in zip(vals, mult):
        diagonal = np.diag(p*s*s)
        eig = np.linalg.eigvalsh(np.block([[diagonal, axial], [axial, -diagonal]]))
        occupied -= count*np.sum(abs(eig))
    return float(occupied/(length*transverse**2))


def pump_cost(y, pump):
    return float(2*pump*np.mean((np.sqrt(y)-np.roll(np.sqrt(y), 1))**2))


def diagonalization(cfg, theta, pump):
    length, h = cfg["spectral_box"], cfg["spectral_amplitude"]
    pattern = np.cos(2*np.pi*np.arange(length)/length)
    flat = filled_energy(np.ones(length), length, theta, +1)
    excursions = []
    for delta in (h, -h):
        y = 1 + delta*pattern
        excursions.append(filled_energy(y, length, theta, +1)-flat+pump_cost(y, pump))
    measured = 2*sum(excursions)/h**2
    theory = kernel(length, theta, pump)
    assert abs(flat + theory["sea_scale"]) < 1e-11
    assert abs(measured-theory["replacement_total"]) < 2e-6
    return dict(cosine_curvature_from_entire_spectrum=measured,
                analytic=theory["replacement_total"])


def domains(cfg, theta, pump):
    contrast = cfg["domain_contrast"]
    out = []
    for length in cfg["domain_lengths"]:
        y = np.repeat([1-contrast, 1+contrast], length//2)
        nxy = cfg["domain_cross_section"]
        flat = filled_energy(np.ones(length), nxy, theta, +1)
        change = filled_energy(y, nxy, theta, +1)-flat+pump_cost(y, pump)
        dark = filled_energy(y, nxy, theta, -1)
        mean_dark = float(np.mean(endpoint(y, -1)**2))
        repaired = change-flat*mean_dark
        assert dark < 0 and repaired > 0
        out.append(dict(length=length, flat_sea_energy=flat, uncorrected=change,
                        extra_half_filled_dark=dark, matched_rotor=repaired,
                        bulk_driving_term=flat*mean_dark))
    assert out[-1]["uncorrected"] < 0 and out[-1]["matched_rotor"] < out[0]["matched_rotor"]
    return out


def run(cfg):
    theta = read(HERE/cfg["material"])[-1]["root"]["angle"]
    ref = read(HERE/cfg["reference"])
    ks = ref["integration"][-1]["massless_sea_gradient"]
    kp = ref["pump_gradient"]
    scales = [sea_scale(n, theta) for n in cfg["integration_orders"]]
    assert abs(scales[-1]-scales[0]) < 1e-11
    a = scales[-1]
    inertia = cfg["rotor_inertia"]
    gamma = math.sqrt(2*inertia*a)
    lines = []
    for y in cfg["rotor_test_y"]:
        flux = gamma*endpoint(y, -1)
        assert abs(flux) < 0.5
        lines.append(dict(y=y, flux=flux, plus=(1-2*flux)/(2*inertia),
                          minus=(1+2*flux)/(2*inertia)))
    cases = []
    for ratio in cfg["compensation_ratios"]:
        mass = (ratio-1)*a/8
        cases.append(dict(ratio=ratio, residual_local_curvature=mass,
                          screening_length=(math.sqrt((ks+kp)/mass) if mass>0 else None)))
    beta = 0.5-ks/(8*(ks+kp))
    return dict(sea_scales=scales, bulk_bright_curvature=-a/8,
                finite_boxes=[kernel(n, theta, kp) for n in cfg["cubic_lengths"]],
                spectral_check=diagonalization(cfg, theta, kp), slabs=domains(cfg, theta, kp),
                rotor_gamma=gamma, rotor_lines=lines, compensation=cases,
                nonlinear=dict(z_at_one=4*(ks+kp), z_prime_at_one=2*ks,
                               static_beta_continuum=beta,
                               optical_bending_quadratic_over_pi=23/4-2*beta))


def close(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, (float, int)):
        return math.isclose(a, b, abs_tol=2e-8, rel_tol=2e-8)
    return a==b


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = run(read(HERE/"inputs.json"))
    target = HERE/"results.json"
    if checking:
        assert close(result, read(target)), "results mismatch"
    else:
        target.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("3461 OK")
