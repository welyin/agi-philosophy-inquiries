"""Finite-width tagged clock gates including the quantum torsion source."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
U, V, M, K = 9.9, .5, 16000., 160.
H0 = 4 * math.acos(1 - U / 96)
DURATION, AREA = .1, math.pi / 4
TIMES = [0., 5., 15., 30., 60.]


def ring(h):
    return 192 * np.sin(h / 8)**2


def spring(n, half_width):
    if n == 1:
        return np.zeros(1), np.zeros((1, 1))
    j = np.arange(1, n + 1)
    x = -half_width + 2 * half_width * j / (n + 1)
    sine = np.sqrt(2 / (n + 1)) * np.sin(np.pi * np.outer(j, j) / (n + 1))
    kinetic = (sine * (np.pi * j / (2 * half_width))**2 / (2 * M)) @ sine.T
    return x, kinetic


def expectation(psi, h):
    return float(np.vdot(psi, h @ psi).real)


def prop(spectrum, psi, t):
    energy, states = spectrum
    return states @ (np.exp(-1j * energy * t) * (states.T @ psi))


def run(n, width):
    # Basis separated-even, left double, right double, separated-odd.
    hop = -math.sqrt(2) * V
    cell = np.array([[U, hop, hop], [hop, 3*U, 0], [hop, 0, U]])
    ec, vc = np.linalg.eigh(cell)
    counts = np.array([1., 2., 0.])
    preload = 24 * math.sin(H0/4) * (counts @ vc[:, 0]**2)
    x, kinetic = spring(n, width)
    mech = kinetic + np.diag(K*x*x/2 - preload*x)
    eye = np.eye(n)
    zero = np.zeros_like(eye)
    f = np.diag(ring(H0+x))
    he = np.block([[mech+f, hop*eye, hop*eye],
                   [hop*eye, mech+2*f+U*eye, zero],
                   [hop*eye, zero, mech+U*eye]])
    ho = mech + f
    even, odd = np.linalg.eigh(he), np.linalg.eigh(ho)
    eg = even[0][0]
    ground = np.r_[even[1][:, 0], np.zeros(n)]
    weights = np.abs(odd[1].T @ ground[:n])**2
    norm = np.sum(weights)
    frequencies = odd[0] - eg
    odd_initial = ground[:n] / np.sqrt(norm)
    odd_torque = preload - np.sum((K*x + 24*np.sin((H0+x)/4))*odd_initial**2)
    source = np.kron(np.eye(4), mech)
    h = np.zeros((4*n, 4*n))
    h[:3*n,:3*n], h[3*n:,3*n:] = he, ho
    bias = np.zeros_like(h)
    bias[3*n:,:n] = bias[:n,3*n:] = eye
    control = AREA / DURATION
    plus = np.linalg.eigh(h + control*bias)
    minus = np.linalg.eigh(h - control*bias)
    launch = prop(plus, ground, DURATION)
    w1 = expectation(launch, h) - eg
    b0 = expectation(ground, bias)
    b1 = expectation(launch, bias)
    assert abs(w1 - control*(b0-b1)) < 1e-10
    initial_support = expectation(ground, source)
    records = []
    for t in TIMES:
        free = np.r_[prop(even, launch[:3*n], t), prop(odd, launch[3*n:], t)]
        end = prop(minus, free, DURATION)
        w2 = control*(expectation(end,bias) - expectation(free,bias))
        work = expectation(end,h) - eg
        assert abs(expectation(free,h) - eg - w1) < 1e-10
        assert abs(work - w1 - w2) < 1e-10 and work >= -1e-12
        support_change = expectation(end,source) - initial_support
        conditional_odd = free[3*n:]
        odd_x = np.sum(x*abs(conditional_odd)**2) / np.vdot(conditional_odd, conditional_odd).real
        correlation = np.sum(weights*np.exp(-1j*frequencies*t)) / norm
        records.append(dict(T=t, weak_clock_modulus=float(abs(correlation)),
                            weak_clock_Re=float(correlation.real), weak_clock_Im=float(correlation.imag),
                            odd_x_before_inverse=odd_x, final_AB_minus_BA=expectation(end,bias),
                            joint_ground_return=float(abs(np.vdot(ground,end))**2),
                            final_odd_probability=float(np.sum(abs(end[3*n:])**2)),
                            inverse_work=w2, net_work=work, support_energy_change=support_change,
                            material_energy_change=work-support_change))
    px = np.sum(abs(ground.reshape(4,n))**2,axis=0)
    xmean = np.sum(x*px)
    return dict(n=n, half_width=width, preload=preload, clamped_clock_gap=U-ec[0],
                ground_energy=eg, mean_x=xmean, width_x=np.sqrt(np.sum((x-xmean)**2*px)),
                edge_ground_probability=float(px[abs(x)>.8*width].sum()), weak_odd_total=norm,
                weak_odd_initial_torque=odd_torque,
                lowest_lines=[dict(gap=w, weight=a, share=a/norm) for w,a in zip(frequencies[:7], weights[:7])],
                launch_work=w1, launch_odd=float(sum(abs(launch[3*n:])**2)), records=records)


def compute():
    held = run(1,1.)
    coarse, fine = run(123,.56),run(161,.65)
    errors = {}
    for key in ["ground_energy","weak_odd_total","launch_work"]:
        errors[key] = abs(coarse[key]-fine[key])
    for key in ["final_AB_minus_BA","joint_ground_return","net_work","odd_x_before_inverse"]:
        errors[key] = max(abs(a[key]-b[key]) for a,b in zip(coarse["records"], fine["records"]))
    assert max(errors.values()) < 2e-8
    assert abs(sum(line["weight"] for line in fine["lowest_lines"])-fine["weak_odd_total"]) < 1e-4
    return dict(inputs=dict(U=U,v=V,t=8,hR=0,hL=H0,M=M,K=K,
                            gate_duration=DURATION,gate_area=AREA,free_times=TIMES),
                clamped=held,quantum_support=fine,cutoff_difference=errors)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-8,abs_tol=2e-9), (a,b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = compute()
    dest = HERE / "independent_results.json"
    if args.check:
        compare(out,json.loads(dest.read_text(encoding="utf-8")))
        print("3362 finite quantum source and rectangular gate checks passed")
    else:
        dest.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf-8")
