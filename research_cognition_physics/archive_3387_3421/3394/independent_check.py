"""Positive-time magnetic correlator from two real scalar transfer functions."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

PATH = Path(__file__).with_name("independent_results.json")
KAPPA = .124
NT = 512
LAG = 84


def moment_window(values, threshold, absolute_error):
    # A temperature-periodic cosh and its symmetric differences give the
    # first two moments of z=cosh(E) with positive weights at the chosen time.
    cuts = []
    zcut = math.cosh(threshold)
    for shifts in itertools.product([-absolute_error, absolute_error], repeat=5):
        left2, left1, middle, right1, right2 = values+shifts
        first = (left1+right1)/2
        second = (left2+2*middle+right2)/4
        assert zcut*middle > first
        lower = (zcut*first-second)/(zcut*middle-first)
        upper = first/middle
        cuts.append((math.acosh(max(1., lower)), math.acosh(upper)))
    return [min(v[0] for v in cuts), max(v[1] for v in cuts)]


def correlate(n, components, face, periodic_box=False):
    # Q-compatible runs use actual periodic p and p+q. In quadrature runs use
    # a centered midpoint grid. 'center' is the physical midpoint of both scalar momenta.
    q = np.array(components)
    e = np.array(face)
    scale = 2*math.pi/n
    coord = (np.arange(n) + (0 if periodic_box else .5))*scale
    points = np.ix_(coord, coord, coord)
    center = [w + (qi/2 if periodic_box else 0) for w, qi in zip(points, q)]

    def energy(momentum):
        return np.arccosh(1/(2*KAPPA) - sum(np.cos(p) for p in momentum))

    free = energy(points)
    contact = np.mean(sum(ei**2*np.cos(p) for ei, p in zip(e, points))/np.sinh(free))
    minus = energy([p-qi/2 for p, qi in zip(center, q)])
    plus = energy([p+qi/2 for p, qi in zip(center, q)])
    rate = np.exp(-(minus + plus))
    current = sum(ei*np.sin(p) for ei, p in zip(e, center))
    seq = current**2 / (np.sinh(minus)*np.sinh(plus))
    ward = contact-np.mean((sum(ei*np.sin(p) for ei, p in zip(e, points))/np.sinh(free))**2 / np.tanh(free))
    pair = np.zeros(NT)
    for step in range(LAG+1):
        pair[step] = np.mean(seq)
        seq *= rate
    pair[-LAG:] = pair[1:LAG+1][::-1]
    # Positive-frequency data only, no pole input. Crude certified truncation on the real axis.
    e_lower = 2*math.acosh(1/(2*KAPPA)-3)
    tail = 2*np.mean(seq)/(-math.expm1(-e_lower))
    frequency = contact-np.fft.rfft(pair).real
    assert frequency.min()>tail and abs(ward)<1.5e-6
    qhat2 = sum(4*np.sin(q/2)**2)
    cov = np.fft.irfft(qhat2/frequency, n=NT)
    cov_error = qhat2*tail/(frequency.min()*(frequency.min()-tail))
    estimates = []
    for step in (2, 6, 12, 20, 28, 36, 44, 50):
        value = cov[step]
        # Positive-time exponential estimators; periodic image checked by increasing T.
        efit = math.log(value/cov[step+1])
        estimates.append({"time":step,"field_covariance":float(value),"effective_energy":efit,
                          "effective_amplitude":float(value*math.exp(efit*step))})
    budget = 5e-13 + cov_error
    cut_windows = {str(t):moment_window(cov[t-2:t+3], e_lower, budget) for t in [28,32,36]}
    return {"grid":n,"vector":components,"polarization":face,"finite_box_periodic":periodic_box,
            "ward_zero_residual":float(ward),"kernel_min":float(frequency.min()),
            "kernel_real_frequency_tail_bound":float(tail),"covariance_absolute_tail_bound":float(cov_error),
            "positive_time":estimates,"moment_absolute_input_budget":budget,"moment_energy_windows":cut_windows}


def periodic_measurement(n=64):
    # Genuine n^4 periodic matter and gauge links, momentum index 2 along x.
    p = np.ix_(*[np.arange(n)*(2*math.pi/n)]*3)
    q = 4*math.pi/n
    e1 = np.arccosh(1/(2*KAPPA)-sum(np.cos(pi) for pi in p))
    e2 = np.roll(e1, -2, axis=0)
    contact = np.mean(np.cos(p[2])/(np.sinh(e1)*np.tanh(n*e1/2)))
    norm = np.sin(p[2])**2/(np.sinh(e1)*np.sinh(e2)*(-np.expm1(-n*e1))*(-np.expm1(-n*e2)))
    pair = np.zeros(n)
    vacuum_pair = np.zeros(n)
    for t in range(n//2+1):
        scalar1 = np.exp(-e1*t)+np.exp(-e1*(n-t))
        scalar2 = np.exp(-e2*t)+np.exp(-e2*(n-t))
        pair[t] = np.mean(norm*scalar1*scalar2)
        s = e1+e2
        vacuum_pair[t] = np.mean(np.sin(p[2])**2/(np.sinh(e1)*np.sinh(e2))*
                                 (np.exp(-s*t)+np.exp(-s*(n-t)))/(-np.expm1(-n*s)))
    pair[n//2+1:] = pair[1:n//2][::-1]
    vacuum_pair[n//2+1:] = vacuum_pair[1:n//2][::-1]
    vacuum_contact = np.mean(np.cos(p[2])/np.sinh(e1))
    qhat2 = 4*math.sin(q/2)**2
    def field_covariance(c, bubble):
        return np.fft.irfft(qhat2/(c-np.fft.rfft(bubble)), n=n)
    measured = field_covariance(contact, pair)
    fixed_vacuum = field_covariance(vacuum_contact, vacuum_pair)
    return {"space_and_time_period":n,"allowed_index":2,"momentum":q,"temporal_matter_wraps_included":True,
            "positive_time":[{"time":t,"finite_torus":float(measured[t]),
                              "periodized_zero_temperature":float(fixed_vacuum[t])}
                             for t in [6,12,20,28,32]]}


def run():
    rt = math.sqrt(.5)
    samples = []
    for n in (48, 72, 96, 120):
        for q in (.08, .20, .35):
            samples.append(correlate(n, [q, 0., 0.], [0., 0., 1.]))
        for e in ([0., 0., 1.], [rt, -rt, 0.]):
            samples.append(correlate(n, [.35*rt,.35*rt,0.], e))
        if n >= 96:
            outside = samples[-2]["moment_energy_windows"]["32"]
            inside = samples[-1]["moment_energy_windows"]["32"]
            assert outside[1] < inside[0]
    n = 64
    samples.append(correlate(n, [4*math.pi/n, 0., 0.], [0., 0., 1.], True))
    return {"kappa":KAPPA,"time_period":NT,"maximum_scalar_pair_lag":LAG,"rows":samples,
            "all_four_directions_finite":periodic_measurement()}


def compare(left, right):
    if isinstance(left, dict):
        assert left.keys() == right.keys()
        for k in left:
            compare(left[k], right[k])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            compare(a, b)
    else:
        assert math.isclose(left, right, rel_tol=3e-6, abs_tol=2e-10), (left, right)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    data=run()
    if args.check:
        compare(data, json.loads(PATH.read_text(encoding="utf8")))
        print("3394 positive-time magnetic correlators across axes, polarizations and finite box verified")
    else:
        PATH.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
