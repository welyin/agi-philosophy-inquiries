"""Time-resolved back reaction of the original filled four-leg sea on one uniform rotor."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
THETA = 0.06346488749200994
RATIO = 0.6334456339281676


def blocks(length):
    # Full periodic momenta 2*pi*j/L; sign, pi shift and axis permutations give identical Gram matrices.
    assert length % 4 == 0
    count = length//4 + 1
    k = 2*math.pi*np.arange(count)/length
    c, s = math.cos(THETA), math.sin(THETA)
    f = 2*(c*np.sin(k) - s*np.sin(3*k))
    b = -2*(s*np.sin(k) + c*np.sin(3*k))
    multiplicity = np.full(count, 4.)
    multiplicity[[0, -1]] = 2
    rows = []
    for sign in (1, -1):
        leg = RATIO * (math.sqrt(5) + sign)/2
        mass = leg*(c + s)
        mass_prime = leg*(c - s)
        for indices in itertools.combinations_with_replacement(range(count), 3):
            i = list(indices)
            permutations = 6 // math.prod(math.factorial(i.count(j)) for j in set(i))
            weight = permutations * np.prod(multiplicity[i]) / length**3
            energy = math.sqrt(mass**2 + f[i] @ f[i])
            parallel = (mass*mass_prime + f[i] @ b[i])/energy
            perpendicular2 = mass_prime**2 + b[i] @ b[i] - parallel**2
            rows.append((weight, energy, parallel, math.sqrt(max(0., perpendicular2))))
    rows = np.array(rows).T
    assert abs(rows[0].sum() - 2) < 1e-13
    return rows


def field(u, energy, parallel, perp):
    c, s = math.cos(u), math.sin(u)
    return perp*s, energy*c + parallel*s, perp*c, -energy*s + parallel*c


def ground_torque(u, table):
    weights, energy, parallel, perp = table
    x, z, xp, zp = field(u, energy, parallel, perp)
    e = np.hypot(x, z)
    return float(weights @ ((x*xp + z*zp)/e))


def quantum_initial(table, length, inertia, u, width):
    """Exact initial torque mean/variance for an unentangled wrapped angular packet and Slater sea."""
    weights, energy, parallel, perp = table
    x, z, xp, zp = field(u, energy, parallel, perp)
    e = np.hypot(x, z)
    torque = ground_torque(u, table)
    m1, m2 = math.exp(-width**2/2), math.exp(-2*width**2)
    matter_noise2 = float(weights @ (((z*xp - x*zp)/e)**2)) * (1 + m2)/(2*length**3)
    even_variance = .5*(-math.expm1(-width**2))**2
    odd_second = -.5*math.expm1(-2*width**2)
    angle_noise2 = torque**2*even_variance + float(weights @ e)**2*odd_second
    kinetic_lower = m1*m1/(8*inertia*length**6*odd_second)
    kinetic_upper = 1/(8*inertia*length**6*width**2)
    return {"angular_std_wrapped": width, "momentum_slope_per_site": m1*torque,
            "intrinsic_force_sd_per_site": math.sqrt(matter_noise2),
            "angular_spread_force_sd_per_site": math.sqrt(angle_noise2),
            "total_force_sd_per_site": math.sqrt(matter_noise2 + angle_noise2),
            "kinetic_energy_per_site_bounds": [kinetic_lower, kinetic_upper],
            "extra_matter_energy_per_site": float(weights @ e)*(-math.expm1(-width**2/2))}


def trajectory(table, length, inertia, offset, step, times):
    weights, energy, parallel, perp = table
    # The finite torus can have a small residual load at the bulk angle.
    finite_center = 0.
    for _ in range(5):
        h = 1.e-5
        derivative = (ground_torque(finite_center + h, table) - ground_torque(finite_center - h, table))/(2*h)
        finite_center -= ground_torque(finite_center, table)/derivative
    u = finite_center + offset
    x, z, _, _ = field(u, energy, parallel, perp)
    initial_energy = np.hypot(x, z)
    rx, rz = -x/initial_energy, -z/initial_energy
    ry = np.zeros_like(rx)
    p = 0.
    x_eq, z_eq, _, _ = field(finite_center, energy, parallel, perp)
    ground_eq = float(-(weights @ np.hypot(x_eq, z_eq)))
    ground_initial = float(-(weights @ initial_energy))
    injected = ground_initial - ground_eq
    assert injected > 0
    maximum_error, crossings, records = 0., [], []
    steps_to_read = {round(t/step) for t in times}
    for n in range(round(times[-1]/step) + 1):
        if n in steps_to_read:
            current_x, current_z, _, _ = field(u, energy, parallel, perp)
            energies = np.hypot(current_x, current_z)
            excited = ((rx + current_x/energies)**2 + ry**2 + (rz + current_z/energies)**2)/4
            excitation_energy = float(weights @ (2*energies*excited))
            kinetic = p*p/(2*inertia)
            records.append({
                "t": n*step, "offset_from_box_equilibrium": u - finite_center,
                "momentum_per_site": p, "rotor_kinetic_fraction": kinetic/injected,
                "excited_particles_per_site": float(weights @ excited),
                "interband_energy_fraction": excitation_energy/injected,
            })
        if n == round(times[-1]/step):
            break
        old_u = u
        u += step*p/(2*inertia)
        x, z, xp, zp = field(u, energy, parallel, perp)
        norm = np.hypot(x, z)
        ux, uz = x/norm, z/norm
        projection = ux*rx + uz*rz
        px, pz = projection*ux, projection*uz
        vx, vy, vz = rx-px, ry, rz-pz
        cx, cy, cz = -uz*ry, uz*rx - ux*rz, ux*ry
        phase = 2*norm*step
        cosine, sine = np.cos(phase), np.sin(phase)
        # Exact spin rotation at fixed angle, including its continuous impulse on the rotor.
        int_sine = 2*np.sin(phase/2)**2/(2*norm)
        int_cosine = sine/(2*norm)
        ix = step*px + int_cosine*vx + int_sine*cx
        iz = step*pz + int_cosine*vz + int_sine*cz
        p -= weights @ (xp*ix + zp*iz)
        rx, ry, rz = (px + cosine*vx + sine*cx,
                      cosine*vy + sine*cy,
                      pz + cosine*vz + sine*cz)
        u += step*p/(2*inertia)
        if (old_u - finite_center)*(u - finite_center) < 0:
            crossings.append((n + (finite_center-old_u)/(u-old_u))*step)
        current_x, current_z, _, _ = field(u, energy, parallel, perp)
        energy_error = p*p/(2*inertia) + weights @ (current_x*rx + current_z*rz) - ground_initial
        maximum_error = max(maximum_error, abs(float(energy_error)))
    assert crossings and max(abs(rx**2 + ry**2 + rz**2 - 1)) < 2.e-10
    assert maximum_error/injected < 0.0015
    return {
        "length": length, "inertia_per_site": inertia, "step": step, "release": offset,
        "box_equilibrium_angle": THETA + finite_center, "stored_energy_per_site": injected,
        "maximum_total_energy_error_relative_to_stored_energy": maximum_error/injected,
        "equilibrium_crossings": crossings,
        "initial_quantum_packet": quantum_initial(table, length, inertia, finite_center + offset, 0.0003),
        "readings": records,
    }


def run():
    slow_times = [0., 15., 30., 45., 60.]
    fast_times = [0., 2., 4., 8., 12., 16., 24.]
    cases = [
        (32, 100., .003, .04, slow_times), (64, 100., .003, .02, slow_times),
        (64, 100., -.003, .02, slow_times), (64, 100., .06, .02, slow_times),
        (32, 1., .003, .02, fast_times), (64, 1., .003, .01, fast_times),
        (64, 1., .003, .005, fast_times),
    ]
    data = {n: blocks(n) for n in {case[0] for case in cases}}
    return {"angle_bulk": THETA, "internal_ratio": RATIO,
            "trajectories": [trajectory(data[n], n, i, d, h, t) for n, i, d, h, t in cases]}


def verify(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            verify(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            verify(x, y)
    else:
        assert math.isclose(a, b, rel_tol=3.e-7, abs_tol=3.e-8), (a, b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    destination = HERE / "independent_results.json"
    if parser.parse_args().check:
        verify(result, json.loads(destination.read_text(encoding="utf8")))
        print("3418 independent finite rotor releases, impulse, and interband energy verified")
    else:
        destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
