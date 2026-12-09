"""Finite-support incident source, a two-bin energy probe and a branch phase invisible in counts."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def transmission(k, gap, coupling):
    cos_q = np.cos(k) + gap / (2*coupling)
    open_channel = (np.abs(cos_q) < 1) & (np.sin(k) > 0)
    result = np.zeros_like(k)
    outgoing = np.arccos(cos_q[open_channel])
    incoming = k[open_channel]
    result[open_channel] = (np.sin(incoming) * np.sin(outgoing)
                            / np.sin((incoming + outgoing)/2)**2)
    return result


def packet_readout(length, size, inp):
    coupling = inp["J_Hz"]
    k0 = np.pi * inp["central_incident_k_in_units_of_pi"]
    n = np.arange(length)
    initial = np.sqrt(2/(length+1))*np.sin(np.pi*(n+1)/(length+1))*np.exp(1j*k0*n)
    k = np.arange(size)*2*np.pi/size
    weights = np.abs(np.fft.fft(initial, n=size))**2/size
    energy = -2*coupling*np.cos(k)
    assert abs(weights.sum()-1) < 2e-13 and abs(weights@energy) < 3e-13
    group_speed = 4*np.pi*coupling*np.sin(k0)
    result = {"length":length, "rms_incident_energy_over_h_Hz":np.sqrt(weights@energy**2),
              "nominal_envelope_passage_s":length/group_speed,
              "wrong_way_weight":weights[(k >= np.pi) | (k == 0)].sum()}
    gap0 = inp["rest_gap_Hz"]
    tau = inp["energy_probe_delay_s"]
    mistakes = []
    for idx, q in enumerate(inp["spectrometer_classes_Q"]):
        gap = gap0 + inp["radius_squared_coefficient_Hz"]*q
        transmitted = weights*transmission(k,gap,coupling)
        success = transmitted.sum()
        # A balanced Fourier analyzer sees the FINAL kinetic energy E-gap.
        # The initial energy E labels incoming k; no per-event E measurement is used.
        prob_zero = (1+np.cos(2*np.pi*tau*(energy-gap+gap0)))/2
        wrong = transmitted@(1-prob_zero if idx == 0 else prob_zero)/success
        mistakes.append(wrong)
        result[f"Q_{q}"] = {"transmission_probability":success,
                             "conditional_analyzer_error":wrong}
    a,b = mistakes
    result["max_transmitted_state_overlap_from_this_probe"] = (
        np.sqrt((1-a)*b) + np.sqrt(a*(1-b)))
    return result


def same_radius(inp):
    radii = [(j-inp["one_based_center_link"])**2 for j in inp["same_radius_links"]]
    assert radii[0] == radii[1]
    gap = inp["rest_gap_Hz"]+inp["radius_squared_coefficient_Hz"]*radii[0]
    k0 = np.pi*inp["central_incident_k_in_units_of_pi"]
    T = transmission(np.array([k0]),gap,inp["J_Hz"])[0]
    phase = np.pi*inp["relative_interface_phase_rad_in_units_of_pi"]
    # A conditional half-line rephasing changes exactly one bond of each sector.
    sites = np.arange(-12,13)
    H = (np.diag(gap*(sites>0)).astype(complex)
         -inp["J_Hz"]*(np.diag(np.ones(24),1)+np.diag(np.ones(24),-1)))
    d = np.exp(1j*phase*(sites>0))
    phased = (d[:,None]*H)*d.conj()[None,:]
    assert np.count_nonzero(np.abs(H-phased)>1e-12) == 2
    assert np.max(np.abs(np.linalg.eigvalsh(H)-np.linalg.eigvalsh(phased))) < 1e-12
    overlap = 1-T+T*np.exp(1j*phase)
    return {"Q":radii[0], "gap_Hz":gap, "plane_wave_transmission":T,
            "transmitted_correct_Bell_probability_base_and_phased":
                [1.,(1+math.cos(phase))/2],
            "transmitted_partner_X_correlation_base_and_phased":[1.,math.cos(phase)],
            "unconditioned_correct_Bell_probability_base_and_phased":[1.,(1+overlap.real)/2],
            "unconditioned_relative_visibility_phased":abs(overlap),
            "unread_equal_phase_flag_transmitted_Bell_probability":
                (3+math.cos(phase))/4,
            "unread_equal_phase_flag_unconditioned_Bell_probability":
                (3+overlap.real)/4}


def rounded(x):
    if isinstance(x, dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    if isinstance(x, (float,np.floating)):
        return float(format(x, ".9g"))
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    inp = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8"))
    packets = []
    for length in inp["sine_envelope_sites"]:
        low, high = [packet_readout(length, n, inp) for n in inp["fft_meshes"]]
        for key in ("Q_0","Q_1"):
            for field in high[key]:
                assert abs(low[key][field]-high[key][field]) < 1e-8
        assert abs(low["max_transmitted_state_overlap_from_this_probe"]
                   -high["max_transmitted_state_overlap_from_this_probe"]) < 5e-8
        packets.append(high)
    result = rounded({"same_radius_interface_test":same_radius(inp),
                      "finite_preparations_asymptotic_scattering":packets})
    path = HERE/"independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8")) == result
        print("3862 independent results verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
