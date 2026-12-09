"""Clamped electrons and a released two-position support with unitary tunnel transport."""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("shared_flux", HERE / "../3787/check.py")
seven = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seven)


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def evolution(cfg):
    old, pin, previous = [read(cfg[k]) for k in ("sheet", "pin", "prior_load")]
    f = old["interaction_over_h_GHz"]
    omega = 2*np.pi*f
    sample = seven.Sample(cfg["flux"], old, pin)
    _, _, bare = sample.matrices(*previous["fixed_twists_rad"])
    def site(key):
        x, y = previous[key]
        return sample.occ[:, x+sample.nx*y]
    a, b = site("A"), site("B")
    h0 = bare + np.diag(sample.u*a)
    q = cfg["q0"]
    left = h0 - np.diag(q*(b-a))
    right = h0 + np.diag(q*(b-a))
    el, ul = np.linalg.eigh(left)
    n = len(el)
    results = {}
    for phase in cfg["phase_slopes"]:
        # Evaluate in local electronic frames of each physical support position.
        transport = np.diag(np.exp(2j*q*phase*b))
        mismatch = (right @ transport-transport @ left) @ ul
        for nu in cfg["empty_tunnel_MHz"]:
            j = nu/(2*f*1000)
            coupling = -j*transport
            h = np.block([[left, coupling.conj().T], [coupling, right]])
            e, v = np.linalg.eigh(h)
            vl, vr = v[:n], v[n:]
            initial = vl.conj().T @ ul
            projector = vr.conj().T @ vr
            gap = e[:, None]-e[None, :]
            g = omega*j
            for temp in cfg["temperatures_K"]:
                w = np.exp(-(el-el[0])*(seven.HK*f*1e9/temp))
                w /= w.sum()
                rho = (initial*w) @ initial.conj().T
                signal = rho*projector.T
                mismatch_sq = float(np.sum(abs(mismatch)**2*w))
                points = {}
                for t in cfg["release_ns"]:
                    evolved = v @ (np.exp(-1j*omega*(e-e[0])*t)[:, None]*initial)
                    l, r = evolved[:n], evolved[n:]
                    prob = float(np.sum(abs(r)**2*w))
                    right_b = float(np.sum(abs(r)**2*w*b[:, None]))
                    coh = np.sum(r.conj()*(coupling@l)*w)
                    tunnel = 2*coh.real
                    diag_energy = np.sum((l.conj()*(left@l) + r.conj()*(right@r))*w).real
                    assert abs(diag_energy-el@w+tunnel)<1e-10
                    assert abs(prob-np.sum(signal*np.exp(-1j*omega*gap*t)).real)<1e-11
                    if g*t <= np.pi/2:
                        assert prob <= np.sin(g*t)**2+1e-10
                    bias = min(1., np.pi * cfg["unmodeled_bias_halfwidth_MHz"]*1e-3 * t)
                    points[str(t)] = {"P_right":prob, "joint_P_right_and_B_occupied":right_b,
                        "loaded_tunnel_energy_over_h_MHz":float(tunnel*f*1000),
                        "electronic_energy_change_over_h_MHz":float((diag_energy-el@w)*f*1000),
                        "probability_error_from_registered_bias":float(bias)}
                averages = {}
                for t in cfg["time_average_end_ns"]:
                    kernel = np.exp(-.5j*omega*gap*t)*np.sinc(f*gap*t)
                    averages[str(t)] = float(np.sum(signal*kernel).real)
                results[f"{phase},{nu},{temp}"] = {"position_after_release_ns":points,
                    "time_average_right":averages, "electronic_tunnel_mismatch_squared_V2":mismatch_sq,
                    "early_quartic_coefficient_per_ns4":float(-g**4/3 - g**2*omega**2*mismatch_sq/12),
                    "opening_work_sd_over_h_MHz":nu/2}
    return results


def agrees(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agrees(a[k],b[k]) for k in a)
    return math.isclose(a,b,rel_tol=2e-6,abs_tol=1e-6)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    result=evolution(read("inputs.json"))
    path=HERE/"results.json"
    if ap.parse_args().check:
        assert agrees(result,read(path))
        print("3790 coupled support motion, source energies, bias allowance and time-average reproduced")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
