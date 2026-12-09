"""From a continuum binding spectrum to independently instrumented ring supports."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def bisect(f, lo, hi):
    assert f(lo) * f(hi) <= 0
    increasing = f(hi) > f(lo)
    for _ in range(85):
        mid = (lo + hi) / 2
        if (f(mid) > 0) == increasing:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def infer(cal):
    length, binding, gap = (cal[k] for k in
                            ("length", "even_binding_below_continuum", "odd_minus_even_gap"))
    ratio = math.sqrt((binding - gap) / binding)
    f = lambda x: math.exp(-ratio * x) + ratio * math.exp(-x) - (1 - ratio)
    upper = 1.
    while f(upper) > 0:
        upper *= 2
    x = bisect(f, 0., upper)
    mass = (x / length) ** 2 / (2 * binding)
    return mass, x / (length * mass * (1 + math.exp(-x)))


def bridge(m, g, length, clock=1., rho=0.):
    strength = m * g
    p = strength * length
    assert p > 1  # the antisymmetric level must actually be bound
    levels, dlog, poles, norms, pressures = [], [], [], [], []
    for s in (1, -1):
        if s == 1:
            pole = bisect(lambda x: x - strength * (1 + math.exp(-x * length)), strength, 2 * strength)
        else:
            # Remove the spurious root at zero before bracketing the normalizable pole.
            pole = bisect(lambda x: (1. if x == 0 else -math.expm1(-x) / x) - 1 / p,
                          0., 2 * p) / length
        ex = math.exp(-pole * length)
        dk = pole * (rho - s * p * ex) / (1 + s * p * ex)
        energy = -pole * pole / (2 * m)
        derivative = -pole * dk / m
        norm = math.sqrt(pole / (2 * (1 + s * (1 + pole * length) * ex)))
        levels.append(energy)
        dlog.append(derivative)
        poles.append(pole)
        norms.append(norm)
        pressures.append(-s * 2 * norm * norm * pole * pole * ex / m)
    e, o = levels
    de, do = dlog
    t = (o - e) / 2
    center = (e + o) / 2
    dt = (do - de) / 2
    dc = (de + do) / 2
    z_e, z_o = math.exp(clock * e), math.exp(clock * o)
    amp = (z_o - z_e) / 2
    diag = (z_o + z_e) / 2
    da = clock * (z_o * do - z_e * de) / 2
    dd = clock * (z_o * do + z_e * de) / 2
    if rho == 0:
        assert np.allclose(pressures, -np.array(dlog) / length, atol=1e-12)
    return dict(mass=m, strength=g, length=length, strength_slope=rho, energies=levels,
                continuum_gaps=[-e, -o], poles=poles, norms=norms, t=t, mean_energy=center,
                log_length_energy_derivatives=dlog, midpoint_pressure_fixed_strength=pressures,
                gamma_H=-dt / t, A_diagonal=diag, A_hop_magnitude=amp,
                gamma_A=-da / amp, A_diagonal_derivative=dd,
                check_gamma_A_formula=-clock * dc - clock * dt / math.tanh(clock * t))


def overlap_integral(a, b, distance):
    if abs(a - b) < 1e-10:
        return math.exp(-a * distance) * (distance + 1 / a)
    return 2 * (a * math.exp(-b * distance) - b * math.exp(-a * distance)) / (a*a - b*b)


def sudden(first, last):
    rows = []
    for j, s in enumerate((1, -1)):
        a, b = first["poles"][j], last["poles"][j]
        norm = first["norms"][j] * last["norms"][j]
        l, r = first["length"], last["length"]
        inner = 2 * norm * (overlap_integral(a, b, abs(l-r)/2) +
                            s * overlap_integral(a, b, (l+r)/2))
        at_old = first["norms"][j] * (1 + s * math.exp(-a*l))
        at_new = first["norms"][j] * (math.exp(-a*abs(r-l)/2) + s*math.exp(-a*(r+l)/2))
        # Instantaneous quench work = occupied state's expectation of V_final - V_initial.
        work = 2 * first["strength"] * (at_old**2 - at_new**2)
        rows.append(dict(parity=s, bound_survival=inner**2, continuum_weight=1-inner**2,
                         quench_work=work, quasistatic_work=last["energies"][j]-first["energies"][j]))
    return rows


def ring_matrix(cfg, m, g, spin, clock, strain=(0., 0.), field=0.):
    lengths = np.array(cfg["side_lengths"]) * np.exp([-strain[0], strain[1]])
    vec = np.array([[1., 1.], [-1., 1.]]) / math.sqrt(2)
    a, b = lengths[:, None] * vec
    corners = np.array([-(a+b)/2, (a-b)/2, (a+b)/2, (b-a)/2])
    mat = cfg["added_positive_diagonal"] * np.eye(8, dtype=complex)
    deriv = np.zeros((2, 8, 8), dtype=complex)
    flux = np.zeros_like(mat)
    data = [bridge(m, g, length, clock) for length in lengths]
    for j in range(4):
        j2, kind = (j + 1) % 4, j % 2
        l, r, next_l = 2*j, 2*j+1, 2*j2
        edge = data[kind]
        oriented_area = (corners[j, 0]*corners[j2, 1]-corners[j, 1]*corners[j2, 0])/2
        phase = spin * cfg["internal_loop_phase"] / 4 + field * oriented_area
        entry = -edge["A_hop_magnitude"] * np.exp(1j * phase)
        sign = (1, -1)[kind]
        for index in (l, r):
            mat[index, index] += edge["A_diagonal"]
            deriv[kind, index, index] -= sign * edge["A_diagonal_derivative"]
        mat[r, l] += entry
        mat[l, r] += entry.conjugate()
        deriv[kind, r, l] += sign * edge["gamma_A"] * entry
        deriv[kind, l, r] += sign * edge["gamma_A"] * entry.conjugate()
        flux[r, l] = 1j * oriented_area * entry
        flux[l, r] = flux[r, l].conjugate()
        connector = cfg["same_site_connector"]
        mat[r, r] += connector
        mat[next_l, next_l] += connector
        mat[r, next_l] -= connector
        mat[next_l, r] -= connector
    idx = [k for i in range(4) for k in (i, (i+1)%4)]
    pos = corners[idx]
    quad = pos[:, 0]**2 - pos[:, 1]**2
    return mat, deriv, flux, quad, data


def ground(cfg, m, g, spin, clock, strain=(0.,0.), field=0.):
    mat = ring_matrix(cfg, m, g, spin, clock, strain, field)[0]
    z, v = np.linalg.eigh(mat)
    return math.log(z[0]) / clock, v[:, 0]


def read_ring(cfg, mass, g, spin, clock):
    mat, du, db, quad, data = ring_matrix(cfg, mass, g, spin, clock)
    vals, states = np.linalg.eigh(mat)
    n, z0 = states[:, 0], vals[0]
    x = np.log(vals / z0)
    dd, weights = np.ones(8)/(clock*z0), np.ones(8)
    dd[1:] = x[1:] / ((vals[1:] - z0)*clock)
    weights[1:] = np.expm1(x[1:]) / x[1:]
    qrn = states.conj().T @ (quad * n)
    ports, force, finite_pressure = [], [], []
    for j, derivative in enumerate(du):
        hu = (states.conj().T @ (derivative @ n)) * dd
        ports.append(float(weights @ np.imag(qrn.conj()*hu) / 4))
        force.append(float(-hu[0].real))
        step = np.eye(2)[j] * cfg["strain_step"]
        finite_pressure.append(-(ground(cfg, mass, g, spin, clock, step)[0] -
                                 ground(cfg, mass, g, spin, clock, -step)[0]) /
                               (2*cfg["strain_step"]))
    corrected = sum(2*s/edge["gamma_A"] for s, edge in zip(ports, data))
    algebra = sum(2*d/edge["gamma_A"] for d, edge in zip(du, data))
    assert np.max(abs((quad[:, None]-quad)*algebra + 8j*db)) < 1e-12
    direct = float(-(n.conj()@db@n).real / (clock*z0))
    field_reads = []
    for b in cfg["magnetic_tests"]:
        up = ground(cfg, mass, g, spin, clock, field=b)[0]
        down = ground(cfg, mass, g, spin, clock, field=-b)[0]
        field_reads.append(dict(field=b, opposite_field_work_difference=up-down,
                                signed_moment=-(up-down)/(2*b)))
    assert np.allclose(force, finite_pressure, atol=2e-8)
    assert abs(corrected-direct) < 2e-14
    return dict(mass=mass, spin=spin, registered_lengths=cfg["side_lengths"], levels=np.log(vals)/clock,
                support_forces=force, finite_difference_forces=finite_pressure,
                gamma_A_types=[e["gamma_A"] for e in data], raw_ports=ports, ordinary_shear=sum(ports),
                raw_fraction=sum(ports)/direct, independent_handles=corrected,
                using_gamma_H=sum(2*s/e["gamma_H"] for s,e in zip(ports,data)),
                direct=direct, held_out_fields=field_reads)


def calculate(p):
    mass, strength = infer(p["calibration"])
    length = p["calibration"]["length"]
    clock = p["positive_inverse_transfer_time"]
    base = bridge(mass,strength,length,clock)
    scans = [bridge(mass*r,strength,l,clock) for r in p["mass_ratios"] for l in p["lengths"]]
    coscaled = [bridge(mass,strength*length/l,l,clock,p["co_scaled_strength_logarithmic_derivative"])
                for l in p["lengths"]]
    last = bridge(mass,strength,p["sudden_stroke_new_length"],clock)
    rings = [read_ring(p["receiver"],mass*r,strength,s,clock) for r in p["mass_ratios"]
             for s in p["receiver"]["spin_sectors"]]
    assert abs(base["energies"][0]+p["calibration"]["even_binding_below_continuum"]) < 1e-13
    assert max(abs(e["gamma_H"]-2) for e in coscaled) < 1e-12
    assert max(abs(e["gamma_A"]-e["check_gamma_A_formula"]) for e in scans+coscaled) < 1e-12
    return dict(inferred_mass=mass,inferred_strength=strength,calibration=base,fixed_material=scans,
                coscaled_material=coscaled,sudden_stroke=sudden(base,last),receiver=rings)


def clean(o):
    if isinstance(o,np.ndarray):
        return clean(o.tolist())
    if isinstance(o,dict):
        return {k:clean(v) for k,v in o.items()}
    if isinstance(o,(tuple,list)):
        return [clean(v) for v in o]
    if isinstance(o,(float,np.floating)):
        return round(float(o),10)
    return o


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-9)
    return a==b


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    mode=parser.parse_args()
    result=clean(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    dest=HERE/"results.json"
    if mode.check:
        assert close(result,json.loads(dest.read_text(encoding="utf-8")))
        print("3521 inverse contact spectra, work, continuum leakage and two ring supports verified")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
