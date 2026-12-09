"""A finite detuning pulse measures signed reaction of the real electric switch."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def unitary(h, time):
    e, v = np.linalg.eigh(h)
    return (v*np.exp(-1j * e * time)) @ v.conj().T


def run():
    d, omega, scale = .6, math.sqrt(1.35), 1.2
    time = math.pi/scale
    unit = np.eye(2)
    x = np.array([[0., 1.], [1., 0.]])
    y = np.array([[0., -1j], [1j, 0.]])
    n = np.diag([0., 1.])
    a = np.diag([-d, d])
    p = .2*np.array([[1., math.sqrt(8)], [math.sqrt(8), -1.]])
    n_e = np.kron(np.kron(n, unit), unit)
    y_e = np.kron(np.kron(y, unit), unit)
    x_e = np.kron(np.kron(x, unit), unit)
    x_p = np.kron(np.kron(unit, x), unit)
    rest = np.kron(np.kron(n, unit), a) + np.kron(np.kron(unit, n), p)
    incoming = np.eye(8)[0]
    data = []
    for order in ("electric_first", "exchange_then_electric"):
        before = incoming if order == "electric_first" else unitary(rest+omega*x_p, time) @ incoming
        octet = np.sum(abs(before[1::2])**2)
        assert abs(octet-(0 if order == "electric_first" else 4/9)) < 3.e-14
        line_weights = np.array([1-octet, octet])
        avals = np.array([-d, d])
        signed_slope = -omega*time*(avals @ line_weights)/(2*scale**2)
        examples = []
        for delta in (.01, .03, .08):
            readings = []
            for detuning in (-delta, delta):
                drive = omega*x_e+detuning*n_e
                after = unitary(rest+drive, time) @ before
                def read(op):
                    return float(np.vdot(after, op @ after).real)
                radii = np.sqrt(omega**2+(avals+detuning)**2/4)
                occupied = (omega*np.sin(radii*time)/radii)**2
                signed = -omega*np.sin(2*radii*time)/radii
                work = float(np.vdot(before, drive@before).real-read(drive))
                assert abs(read(y_e)-line_weights@signed) < 3.e-14
                assert abs(read(n_e)-line_weights@occupied) < 3.e-14
                assert abs(work-line_weights@(avals*occupied)) < 3.e-14
                readings.append({"detuning":detuning, "Y": read(y_e), "active_probability":read(n_e),
                                 "drive_switch_mean_work":work})
            examples.append({"detuning_magnitude":delta, "negative_and_positive":readings,
                             "odd_Y_slope":(readings[1]["Y"]-readings[0]["Y"])/(2*delta)})
        data.append({"order":order, "electric_initial_octet_probability":float(octet),
                     "zero_detuning_signed_slope":float(signed_slope),"examples":examples})
    # K=integral U^dagger n U dt, exact via the eigenbasis integral for each charge line.
    dwell = []
    for dis in (-d, d):
        e, v = np.linalg.eigh(omega*x+dis*n)
        difference = e[:, None]-e[None, :]
        integ = time*np.sinc(difference*time/(2*math.pi))*np.exp(.5j*time*difference)
        k = v @ ((v.T @ n @ v)*integ) @ v.T
        mean = float(k[0,0].real)
        var = float((k @ k)[0,0].real-mean**2)
        assert abs(mean/time-15/32) < 3.e-14 and abs(var/time**2-15/1024) < 3.e-14
        dwell.append({"electric_centered_energy":dis, "mean":mean, "variance":var,
                      "off_diagonal_of_integrated_operator":float(k[1,0].real)})
    return {"hbar":1, "Rabi_drive":omega, "segment_duration":time, "orders":data, "unbiased_dwell":dwell}


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a, (float,int)):
        return math.isclose(a,b,rel_tol=2.e-10,abs_tol=2.e-12)
    return a == b


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    out = Path(__file__).with_name("independent_results.json")
    result = run()
    if cli.parse_args().check:
        assert same(result, json.loads(out.read_text(encoding="utf-8")))
        print("3480 independent check passed")
    else:
        out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
