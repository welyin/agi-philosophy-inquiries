"""Finite-cycle displacement and work in two isospectral lattice media."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PI = np.pi
SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def predicted(kx, sense, gap, omega, harmonic):
    """Orbital contribution only. A complete cycle cancels scalar drift under reversal."""
    theta = harmonic * kx
    r = gap / omega
    ell = np.sqrt(r*r + 1 + 2*sense*r*np.cos(theta))
    shift = (sense * PI * harmonic * r * np.sin(theta) * (r + sense * np.cos(theta))
             / ell**2 * (1 - np.sinc(2 * ell)))
    excited = (np.sin(theta) * np.sin(PI * ell) / ell)**2
    return shift, excited


def midpoint_check(kx, sense, gap, omega, harmonic, steps=4096):
    """Independent lab-frame spin evolution with current and external force work."""
    theta = harmonic * kx
    phase = PI / 2
    spinor = np.array([-np.exp(-1j*phase)*np.sin(theta/2), np.cos(theta/2)])
    period = 2*PI/omega
    dt = period / steps
    quarter_angle = gap * dt / 4
    identity = np.eye(2)
    displacement = work = 0.0
    for j in range(steps):
        q = sense * omega * (j + .5) * dt
        nx = np.array([np.sin(theta)*np.sin(q), np.sin(theta)*np.cos(q), np.cos(theta)])
        dx = harmonic * np.array([np.cos(theta)*np.sin(q), np.cos(theta)*np.cos(q), -np.sin(theta)])
        dy = np.array([np.sin(theta)*np.cos(q), -np.sin(theta)*np.sin(q), 0])
        half = np.cos(quarter_angle)*identity - 1j*np.sin(quarter_angle)*np.tensordot(nx, SIGMA, 1)
        middle = half @ spinor
        expectation = np.real([np.vdot(middle, pauli @ middle) for pauli in SIGMA])
        displacement += dt * gap/2 * np.dot(dx, expectation)
        work += dt * sense*omega * gap/2 * np.dot(dy, expectation)
        spinor = half @ middle
    upper = np.array([np.cos(theta/2), np.exp(1j*phase)*np.sin(theta/2)])
    return displacement, work, abs(np.vdot(upper, spinor))**2


def packet_case(data, orientation):
    # One momentum in y, a localized packet in x. k_y can also be incoherently averaged.
    n = data["momentum_grid"]
    center, width = data["kx_center"], data["packet_halfwidth"]
    k = 2*PI*np.fft.fftfreq(n)
    x = np.fft.fftfreq(n)*n
    offset = (k-center+PI) % (2*PI) - PI
    envelope = np.where(abs(offset) < width, np.cos(PI*offset/(2*width))**2, 0.)
    envelope /= np.linalg.norm(envelope)
    theta = data["harmonic"]*k if orientation else np.zeros_like(k)
    initial = np.stack([-np.sin(theta/2), np.cos(theta/2)], axis=1) * envelope[:, None]
    omega, gap = data["omega"], data["gap_C"]
    r = gap/omega
    time = 2*PI/omega
    scalar = data["scalar_hopping_x"]*(1-np.cos(k)) + data["scalar_hopping_y"]
    def centroid(state):
        density = np.sum(abs(np.fft.ifft(state, axis=0))**2, axis=1)*n
        assert abs(density.sum()-1) < 1e-12
        return np.dot(x, density), density[abs(x)>n/4].sum()
    initial_center, _ = centroid(initial)
    observed, energies, tails = [], [], []
    for force in (1, -1):
        sense = force * orientation
        if orientation:
            ell = np.sqrt(r*r+1+2*sense*r*np.cos(theta))
            xx, zz = r*np.sin(theta)/ell, (r*np.cos(theta)+sense)/ell
            spun = np.stack([zz*initial[:,0] + xx*initial[:,1],
                             xx*initial[:,0] - zz*initial[:,1]], axis=1)
            final = -(np.cos(PI*ell)[:,None]*initial - 1j*np.sin(PI*ell)[:,None]*spun)
            analytic_shift, excited = predicted(k, sense, gap, omega, data["harmonic"])
        else:
            final = np.exp(.5j*gap*time)*initial
            analytic_shift, excited = 0., np.zeros_like(k)
        final = np.exp(-1j*time*scalar)[:, None]*final
        measured, tail = centroid(final)
        direct = measured - initial_center
        control = np.dot(envelope**2, time*data["scalar_hopping_x"]*np.sin(k)+analytic_shift)
        assert abs(direct-control) < 3e-5
        observed.append(direct)
        energies.append(gap*np.dot(envelope**2, excited))
        tails.append(tail)
    return {"mean_displacements": observed, "half_difference": (observed[0]-observed[1])/2,
            "work_absorbed_by_particle": energies, "largest_outer_quarter_probability": max(tails)}


def run(data):
    center, gap = data["kx_center"], data["gap_C"]
    width, h, omega = data["packet_halfwidth"], data["harmonic"], data["omega"]
    expected_center = 1.5*PI
    for direction in (1,-1):
        shift, exc = predicted(center, direction, gap, omega, h)
        assert abs(exc)<1e-12 and abs(shift-direction*expected_center)<1e-12
    probes=[]
    for offset, direction in ((0,1), (.11,-1), (-.19,1)):
        k = center+offset
        measured, work, excited = midpoint_check(k, direction, gap, omega, h)
        exact, exc = predicted(k, direction, gap, omega, h)
        assert abs(measured-exact)<4e-6 and abs(work-gap*exc)<3e-6 and abs(excited-exc)<2e-6
        probes.append({"offset":offset,"sense":direction,"shift":exact,"excitation":exc,"work":gap*exc})
    packets={str(s):packet_case(data,s) for s in (0,1,-1)}
    assert abs(packets["1"]["half_difference"]+packets["-1"]["half_difference"])<1e-10
    sin_edge=np.sin(h*width)
    r=gap/omega
    lower=np.sqrt(r*r+1-2*r*sin_edge)
    bound=PI*h*r*np.cos(h*width)*(r-sin_edge)/(r*r+1+2*r*sin_edge)*(1-1/(2*PI*lower))
    exc_bound=(PI*2*r*sin_edge/((2+lower)*lower))**2
    assert packets["1"]["half_difference"]>=bound
    return {"center_exact_revival_half_displacement":expected_center,
            "center_adiabatic_limit":2*PI,"packets":packets,"direct_lab_tests":probes,
            "uniform_packet_min_half_difference":bound,"uniform_packet_max_excitation":exc_bound}


def clean(obj):
    if isinstance(obj,dict): return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,list): return [clean(v) for v in obj]
    if isinstance(obj,(float,np.floating)): return 0.0 if abs(obj)<1e-10 else float(f"{obj:.8g}")
    return obj


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=clean(run(json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))))
    output=ROOT/"results.json"
    body=json.dumps(result,indent=2)+"\n"
    if parser.parse_args().check:
        if result!=json.loads(output.read_text(encoding="utf-8")):
            raise SystemExit("Saved results differ.")
    else:
        output.write_text(body,encoding="utf-8")
    print("2590",hashlib.sha256(body.encode()).hexdigest()[:12])
