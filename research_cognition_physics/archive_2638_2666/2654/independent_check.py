"""Mirror-branch recoil and one return in the original K=Delta cavity."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SIDE = 0.67


def potential_derivatives(q):
    left = 4.0 * np.exp(-2 * q)
    right = np.exp(2 * q)
    frequency = np.sqrt((left + right) / 5)
    first = (right - left) / (5 * frequency)
    second = 2 * frequency - first**2 / frequency
    third = 2 * first - 2 * first * second / frequency + first**3 / frequency**2
    return q * q / 2 + frequency, q + first, 1 + second, third


def rhs(state):
    q, p, m11, m12, m21, m22, _, _, _, _ = state
    _, force_gradient, curvature, cubic = potential_derivatives(q)
    c = (m11 + 1j * m12) / np.sqrt(2)
    a1 = cubic * abs(c) ** 2 * c / 2
    a3 = cubic * c**3 / np.sqrt(6)
    return np.array([p, -force_gradient, m21, m22, -curvature*m11,
                     -curvature*m12, a1.real, a1.imag, a3.real, a3.imag])


def integrate(period, intervals):
    state = np.array([0., 0., 1., 0., 0., 1., 0., 0., 0., 0.])
    step = period / intervals
    for _ in range(intervals):
        k1 = rhs(state)
        k2 = rhs(state + step * k1 / 2)
        k3 = rhs(state + step * k2 / 2)
        k4 = rhs(state + step * k3)
        state += step * (k1 + 2*k2 + 2*k3 + k4) / 6
    return state


def endpoint_period():
    period = 3.79
    for _ in range(3):
        state = integrate(period, 768)
        _, first, _, _ = potential_derivatives(state[0])
        period += state[1] / first
    return period


def cutoff(q):
    t = np.clip((0.62 - np.abs(q)) / 0.10, 0, 1)
    value = t.copy()
    interior = (t > 0) & (t < 1)
    v = t[interior]
    left, right = np.exp(-1/v), np.exp(-1/(1-v))
    value[interior] = left / (left + right)
    return value


def dirichlet_packet(h, period, spatial_steps, time_steps):
    # Odd extension in x=q+SIDE gives exact Dirichlet grid endpoints.
    index = np.arange(2*spatial_steps)
    dx = 2*SIDE / spatial_steps
    x = index * dx
    q = np.minimum(x, 4*SIDE-x) - SIDE
    physical = slice(1, spatial_steps)
    psi = (cutoff(q) * np.exp(-q*q/(2*h))).astype(complex)
    psi[spatial_steps:] *= -1
    psi[[0, spatial_steps]] = 0
    psi /= np.linalg.norm(psi[physical])
    dt = period / time_steps
    v = potential_derivatives(q)[0]
    vhalf = np.exp(-0.5j * dt * v / h)
    vfull = vhalf * vhalf
    k = 2*np.pi * np.fft.fftfreq(len(index), dx)
    kinetic = np.exp(-0.5j * dt * h * k*k)
    psi *= vhalf
    for step in range(time_steps):
        psi = np.fft.ifft(kinetic * np.fft.fft(psi))
        psi *= vfull if step+1 < time_steps else vhalf
    state = psi[physical]
    odd = (state - state[::-1])/2
    norm_error = abs(np.vdot(state, state).real - 1)
    assert norm_error < 1e-10
    return 2*np.vdot(odd, odd).real / h


def main_results():
    period = endpoint_period()
    coarse = integrate(period, 1024)
    fine = integrate(period, 2048)
    coefficient = 2 * np.sum(fine[6:]**2)
    assert 0.03867 < coefficient < 0.03868
    assert max(abs(fine[:2])) < 2e-9
    assert abs(fine[4] - 0.052887019) < 1e-8
    assert np.max(np.abs(fine - coarse)) < 2e-9
    quantum = []
    for h in (0.004, 0.002, 0.001):
        first = dirichlet_packet(h, period, 512, 1024)
        second = dirichlet_packet(h, period, 512, 2048)
        third = dirichlet_packet(h, period, 1024, 4096)
        grid_check = dirichlet_packet(h, period, 1024, 2048)
        extrapolated = (4*third-grid_check)/3
        assert abs(second-grid_check) < 2e-7
        quantum.append(dict(h=h, loss_over_h_coarse=round(first, 9),
                            loss_over_h_medium=round(second, 9),
                            loss_over_h_fine=round(third, 9),
                            spatial_doubling_shift_at_2048=round(abs(second-grid_check), 9),
                            last_time_doubling_shift=round(abs(third-grid_check), 9),
                            time_richardson_estimate=round(extrapolated, 9)))
    deviations = [abs(row["time_richardson_estimate"]-coefficient) for row in quantum]
    assert deviations[2] < deviations[1] < deviations[0]
    return dict(period=round(period, 10), final_center=[round(x, 9)+0. for x in fine[:2]],
                monodromy=[round(x, 9)+0. for x in fine[2:6]],
                cubic_integrals=[round(x, 9) for x in fine[6:]],
                gaussian_loss_coefficient=round(coefficient, 9),
                max_rk4_1024_to_2048_change=round(np.max(np.abs(fine-coarse)), 11),
                dirichlet_window=[-SIDE,SIDE], quantum_runs=quantum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = json.dumps(main_results(), indent=2, ensure_ascii=False) + "\n"
    target = ROOT / "independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != content:
            raise SystemExit("stored results differ")
    else:
        target.write_text(content, encoding="utf-8")
    print("round 2654 independent PASS", hashlib.sha256(content.encode()).hexdigest()[:12])
