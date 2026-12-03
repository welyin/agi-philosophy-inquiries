"""A gapped probe, a positive-k_v packet, and signed scalar receipts."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def clock_and_window(ends, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    t = (nodes+1)/2
    smooth = weights*np.exp(-1/(t*(1-t)))
    return np.log(ends[0])+t*math.log(ends[1]/ends[0]), smooth/sum(smooth)


def packet_amplitude(tau, cfg, previous, order):
    u = np.exp(tau)
    v = -1/(2*u)
    om, f = previous["omega"], previous["f"]
    X = np.cos(om*(u-cfg["rosen_center_u"]))
    U = np.tan(om*(u-cfg["rosen_center_u"]))/om
    nodes, weights = np.polynomial.legendre.leggauss(order)
    lo, hi = cfg["positive_band_kappa"]
    k = (lo + (nodes+1)*(hi-lo)/2)[:, None]
    weights = (weights*(hi-lo)/2)[:, None]
    s = cfg["sigma_transverse"]
    slope = math.sqrt(2*f)*om
    transverse_integral = 2*math.sqrt(math.pi)*s/(1+1j*s*s*U/k)
    norm = 2j*slope/(f*(2*math.pi)**1.5*math.sqrt(2*(hi-lo)))
    return norm*np.sum(weights*np.sqrt(k)*np.exp(-1j*k*v)*transverse_integral, axis=0)/X


def contacts(cfg, prev, order):
    alpha = beta = 0j
    parts = []
    for ends in cfg["activated_windows"]:
        tau, w = clock_and_window(ends, order)
        amp = packet_amplitude(tau, cfg, prev, order)
        detector = np.exp(1j*cfg["clock_gap"]*tau)
        a = (w*detector) @ amp / 2
        b = (w*detector) @ amp.conj() / 2
        alpha, beta = alpha+a, beta+b
        parts.append(b)
    return [float(abs(alpha)**2), float(abs(beta)**2),
            float(abs(parts[0]-parts[1])**2)]


def tagged(p, a, b):
    # Populations multiply the no-postselection launch probability in each
    # independently prepared detector setting. Coefficients are per g^2.
    records = []
    for m in (0, 1):
        records.append({
            "m": m,
            "g_up_mode_down": round(float(p[m+1])*(m+1)*a, 10),
            "e_down_mode_up": round(float(p[m])*(m+1)*a, 10),
            "e_down_mode_down": round(float(p[m+1])*(m+1)*b, 10),
            "g_up_mode_up": round(float(p[m])*(m+1)*b, 10),
            "common_signed_ratio": str(p[m+1]/p[m]),
        })
    return records


def compute():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    prev = json.loads((HERE.parent/"2567/inputs.json").read_text(encoding="utf-8"))
    assert prev["a"] == prev["f"] == 1
    assert cfg["activated_windows"] == [prev["first_u"], prev["second_u"]]
    calc = [contacts(cfg, prev, order) for order in cfg["quadrature_orders"]]
    assert np.max(np.abs(np.array(calc[0])-np.array(calc[1]))) < 2e-8
    a, b, bminus = calc[-1]
    assert min(a,b,bminus) > 1e-7
    sources = []
    for nums in cfg["populations_n012"]:
        p = [Fraction(x, cfg["denominator"]) for x in nums]
        assert sum(p) == 1 and p[0] > p[1] > p[2] > 0
        mean = sum(i*pi for i, pi in enumerate(p))
        assert mean == Fraction(4, 7)
        receipts = tagged(p, a, b)
        for r in receipts:
            assert abs(r["g_up_mode_down"]/r["e_down_mode_up"]
                       -float(Fraction(r["common_signed_ratio"]))) < 2e-7
        sources.append({"mean_n": str(mean), "populations": [str(x) for x in p],
                        "two_microscopic_receipts": receipts,
                        "top_g_to_e_n2_to_n3_per_g_squared": round(3*float(p[2])*b, 10),
                        "unresolved_g_to_e_selected_mode_per_g_squared":
                            round(float(mean)*a+(float(mean)+1)*b, 10)})
    assert sources[0]["unresolved_g_to_e_selected_mode_per_g_squared"] == sources[1]["unresolved_g_to_e_selected_mode_per_g_squared"]
    lo, hi = cfg["positive_band_kappa"]
    shift = 10*math.pi
    t = float(np.sinc((hi-lo)*shift/(2*math.pi))**2)
    assert math.isclose(t, 4/math.pi**2, abs_tol=1e-12)
    rates = []
    for nums in cfg["populations_n012"]:
        rates.append(sum(p*t**n/cfg["denominator"] for n, p in enumerate(nums)))
    assert math.isclose(rates[1]-rates[0], (1-t)**2/28, abs_tol=1e-12)
    phase_read = {"single_particle_mode_return": round(t, 10),
                  "full_batch_returns": [round(r, 10) for r in rates],
                  "difference_second_minus_first": round(rates[1]-rates[0], 10)}
    floors = [(m+1)*lo-m*hi for m in (0,1,2)]
    mass_cost = cfg["clock_gap"]*cfg["end_reading_u"]
    return {"round": 2568, "packet_absorption_kernel_per_g_squared": round(a, 10),
            "separately_calibrated_null_translation": phase_read,
            "packet_creation_kernel_per_g_squared": round(b, 10),
            "same_vacuum_creation_opposite_second_window": round(bminus, 10),
            "sources": sources, "minimum_upward_null_charge_per_shell_0_to_2": [round(v, 6) for v in floors],
            "detector_null_charge_cost_relative_to_control": round(mass_cost, 6),
            "vacuum_to_packet_minimum_drive_null_charge_relative_to_control": round(lo+mass_cost, 6)}


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--check", action="store_true")
    args = pa.parse_args()
    out = (json.dumps(compute(), sort_keys=True, indent=2)+"\n").encode()
    target = HERE/"results.json"
    if args.check:
        if target.read_bytes()!=out:
            raise SystemExit("2568 result mismatch")
    else:
        target.write_bytes(out)
    print("2568", hashlib.sha256(out).hexdigest()[:12])
