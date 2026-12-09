"""Predict the quantum spring response from the original hopping and every occupied mode."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def evaluate(inp, k, populations):
    length = inp["sites"]
    j = np.arange(length)
    wave = 2*np.pi/length
    profile = np.sqrt(2/length)*np.cos(wave*(j+0.5))
    lines = {}
    static_checks = []
    for charge, population in zip(inp["charges"], populations):
        twist = wave*charge*k/inp["link_order"]
        p = j*wave-twist
        levels = -2*inp["bare_J"]*np.cos(p)
        filled = set(np.argsort(levels)[:population])
        for i in filled:
            for shift in (1, -1):
                target = (i+shift) % length
                if target in filled:
                    continue
                delta = float(levels[target]-levels[i])
                assert delta > 1e-8
                key = round(delta, 10)
                amplitude = np.sqrt(2/length)*np.cos(p[i]+shift*wave/2)
                lines[key] = lines.get(key, 0.0)+amplitude**2
        # Finite strain in the actual site Hamiltonian; refills the same fixed spin sector.
        energies = []
        step = 2e-4
        for distortion in (-step,0,step):
            h = np.zeros((length,length),complex)
            h[(j+1)%length,j] = -(inp["bare_J"]-distortion*profile)*np.exp(1j*twist)
            h += h.conj().T
            energies.append(sum(np.linalg.eigvalsh(h)[:population]))
        static_checks.append((energies[0]-2*energies[1]+energies[2])/step**2)
    chi = 2*sum(weight/gap for gap,weight in lines.items())
    assert abs(sum(static_checks)+chi) < 2e-6
    omega = inp["oscillator_gap_over_J"]
    resonant = sum(w for d,w in lines.items() if abs(d-omega)<1e-8)
    return {"gap_and_bond_weight":[[d,round(w,9)] for d,w in sorted(lines.items())],
            "static_reduction_over_g_squared":round(chi,8),
            "equal_time_variance":round(sum(lines.values()),8),
            "resonant_first_order_splitting_over_g":round(np.sqrt(2*resonant),9)}


def run(inp):
    result = {}
    for branch in inp["branches"]:
        k, populations = branch["k"], branch["occupation"]
        spectra = evaluate(inp,k,populations)
        assert spectra == evaluate(inp,inp["link_order"]-k,populations)
        # In a fixed spin/flux sector, the mobile reference can be adiabatically
        # detached before spectroscopy. Bound its two lowest eigenvalues by a Schur complement.
        length = inp["sites"]
        carrier = inp["reference"]
        gaps = []
        for q,n in zip(inp["charges"], populations):
            p = 2*np.pi*(np.arange(length)-q*k/inp["link_order"])/length
            e = np.sort(-2*inp["bare_J"]*np.cos(p))
            gaps.append(e[n]-e[n-1])
        d = min(gaps)
        orbital_gap = 2*carrier["mobile_J"]*(1-np.cos(2*np.pi/length))
        exchange = carrier["max_exchange_K"]
        correction = exchange**2/(orbital_gap-exchange-d/2)
        assert correction < d/2
        spectra["min_gap_during_reference_release_over_J"] = round(d/2, 9)
        spectra["Schur_error_at_midgap_over_J"] = round(correction, 9)
        result[branch["label"]] = spectra
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("3170 spring spectra, static strain, conjugate sectors OK")
    else:
        print(json.dumps(result,indent=2))
