"""Finite-step calorimetry, clamp-force covariance and a work-store identifiability test."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
OUTPUT = HERE / "independent_results.json"
CONTRAST = 3 / 5


def spectrum(q):
    signs = np.array([-1., 1.])
    radicand = np.cosh(2*q) + signs*CONTRAST*np.sinh(2*q)
    levels = np.sqrt(radicand)
    slopes = (np.sinh(2*q) + signs*CONTRAST*np.cosh(2*q)) / levels
    curvatures = levels + (1-CONTRAST**2) / levels**3
    return levels, slopes, curvatures


def gibbs(energies, beta):
    weights = np.exp(-beta*(energies - min(energies)))
    return weights / sum(weights)


def run_cycle(n, eta, beta, spring, q0, amplitude, phase=0.):
    q = q0 + amplitude * np.cos(2*np.pi*np.arange(n)/n + phase)
    levels, slopes, _ = (np.asarray(seq) for seq in zip(*(spectrum(x) for x in q)))
    probabilities = np.array([gibbs(e, beta)[1] for e in levels])
    high_offset = 0.
    for high in np.roll(probabilities, -1):
        high_offset = eta * high_offset + (1-eta)*high
    high_initial = high_offset / (1-eta**n)

    # Basis: low/low, low/high, high/low, high/high (photon then meter).
    shell_rotation = np.eye(4)
    shell_rotation[1:3, 1:3] = [
        [math.sqrt(eta), -math.sqrt(1-eta)],
        [math.sqrt(1-eta), math.sqrt(eta)],
    ]
    probability_channel = np.abs(shell_rotation)**2
    high = high_initial
    wall_work = meter_heat = support_work = 0.
    forces = []
    for j in range(n):
        nxt = (j+1) % n
        photon = np.array([1-high, high])
        forces.append(spring*q[j] + photon @ slopes[j])
        wall_work += photon @ (levels[nxt]-levels[j])
        support_work += spring*(q[nxt]**2 - q[j]**2)/2
        meter = np.array([1-probabilities[nxt], probabilities[nxt]])
        joint = (probability_channel @ np.kron(photon, meter)).reshape(2, 2)
        gap = levels[nxt, 1]-levels[nxt, 0]
        meter_heat += gap*(joint[:, 1].sum()-meter[1])
        high = joint[1, :].sum()
    assert abs(high-high_initial) < 1.e-13 and abs(support_work) < 1.e-13
    assert abs(meter_heat-wall_work) < 1.e-13
    response = 2*np.dot(forces, np.exp(-2j*np.pi*np.arange(n)/n-1j*phase))/(n*amplitude)
    return float(wall_work), float(meter_heat), response


def run():
    n, eta, q0 = 32, 0.8, 0.12
    case = json.loads((STAGE/'2645'/'inputs.json').read_text(encoding='utf-8-sig'))
    support = json.loads((STAGE/'2653'/'inputs.json').read_text(encoding='utf-8-sig'))
    aspect = float(case['final_aspect'])
    endpoint = spectrum(math.log(aspect)/2)[0]
    p_end = float(case['final_high_probability'])
    beta = math.log((1-p_end)/p_end)/(endpoint[1]-endpoint[0])
    spring = float(support['spring_over_photon_energy'])
    energy, slopes, curvatures = spectrum(q0)
    probability = gibbs(energy, beta)
    variance = probability.prod()*(slopes[1]-slopes[0])**2
    theta = 2*math.pi/n
    susceptibility_inf = spring+probability @ curvatures
    transfer = (1-eta)/(1-eta*np.exp(-1j*theta))
    susceptibility = susceptibility_inf - beta*variance*transfer
    spectral_density = variance*(1-eta**2)/(1-2*eta*math.cos(theta)+eta**2)
    work_prediction = n*beta/2*(1-math.cos(theta))*spectral_density
    kernel = eta*np.eye(2) + (1-eta)*np.tile(probability, (2, 1))
    centered = slopes-probability@slopes
    correlations = [float((probability*centered) @ np.linalg.matrix_power(kernel,k) @ centered)
                    for k in range(65)]
    assert np.allclose(correlations, variance*eta**np.arange(65), atol=2.e-15)
    spectral_partial = correlations[0]+2*sum(c*math.cos(k*theta) for k,c in enumerate(correlations[1:],1))
    rest = 2*variance*eta**65/(1-eta)
    assert abs(spectral_partial-spectral_density) <= rest
    samples = []
    for amplitude in (0.01, 0.005, 0.0025, 0.00125):
        work, heat, response = run_cycle(n, eta, beta, spring, q0, amplitude)
        phase_work = run_cycle(n, eta, beta, spring, q0, amplitude, math.pi)[0]
        assert abs(phase_work-work) < 1.e-13
        samples.append(dict(amplitude=amplitude, work=work, meter_heat=heat,
                            work_over_a2=work/amplitude**2,
                            relative_error=abs(work/amplitude**2/work_prediction-1),
                            force_real=response.real, force_imag=response.imag))
    assert all(3.8 < old['relative_error']/new['relative_error'] < 4.2
               for old,new in zip(samples,samples[1:]))
    assert abs(samples[-1]['force_real']-susceptibility.real) < 0.0005
    assert abs(samples[-1]['force_imag']-susceptibility.imag) < 0.0005
    assert abs(samples[-1]['work_over_a2']/work_prediction-1) < 0.0001
    # Separate frozen-rail/dephasing run with identical static canonical population.
    level_path = np.array([spectrum(q0+0.01*np.cos(j*theta))[0] for j in range(n)])
    frozen_work = ((np.roll(level_path, -1, axis=0)-level_path)@probability).sum()
    assert abs(frozen_work) < 1.e-14
    return dict(round=2655, units="Delta=k_B=1", prior=[2645,2646,2653],
                n=n,eta=eta,q0=q0,beta=beta, q0_high=probability[1],
                gap=float(energy[1]-energy[0]), force_variance=variance, covariances=correlations[:5],
                transition_low_to_high=kernel[0,1],transition_high_to_low=kernel[1,0],
                spectrum=spectral_density, truncated_spectrum=spectral_partial,
                truncated_tail_bound=rest, frozen_stiffness=susceptibility_inf,
                force_linear=[susceptibility.real,susceptibility.imag], work_limit=work_prediction,
                frozen_closed_work=float(frozen_work), cycles=samples,
                alternate_meter_response=0., alternate_work_store_gain=samples[0]['work'])


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    if isinstance(obj, (float,np.floating)):
        return 0. if abs(obj)<1.e-14 else float(f"{obj:.9g}")
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(rounded(run()), ensure_ascii=False, indent=2)+"\n"
    if args.check:
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != json.loads(payload):
            raise SystemExit("stored independent result differs")
    else:
        OUTPUT.write_text(payload, encoding="utf-8")
    print("2655 independent PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
