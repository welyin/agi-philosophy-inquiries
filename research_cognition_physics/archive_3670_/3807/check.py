"""Bragg transfer on the Fabbri apparatus: fit summaries, pulse work, and absolute gain."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import tarfile

import numpy as np


HERE = Path(__file__).resolve().parent


def checked_source(cfg, archive, publication):
    if publication is not None:
        assert hashlib.sha256(publication.read_bytes()).hexdigest() == cfg["paper_sha256"]
    if archive is not None:
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == cfg["source_sha256"]
        with tarfile.open(archive) as tar:
            assert sorted(tar.getnames()) == sorted(cfg["source_members"])
            src = tar.extractfile("manuscript_01-2015.tex").read().decode("latin1")
            for key in ["q_um_inverse","momentum_center_kHz","energy_kernel_center_kHz",
                        "momentum_width_kHz","energy_kernel_width_kHz"]:
                val, err = cfg[key]
                assert f"{val:.1f}\\pm{err:.1f}" in src.replace(" ","")


def edges(pair):
    value, err = pair
    return [value-err, value+err]


def gaussian_energy_ratio(center, width, hz, convert):
    """Ratio of frequency-weighted fit heights at the same two positive frequencies."""
    a,b = hz
    sigma = width / convert
    return (b/a) * math.exp((b-a)*(center-(a+b)/2)/sigma**2)


def two_level_edge(f0, f, coupling, pulse):
    # The moving grating couples 0 and hbar*q; entries in ordinary Hz.
    hs = np.array([[0,coupling/2],[coupling/2,f0-f]])
    levels, modes = np.linalg.eigh(hs)
    out = modes @ (np.exp(-2j*np.pi*levels*pulse) * modes[0])
    pop = float(abs(out[1])**2)
    off_hz = -coupling*(out[0].conjugate()*out[1]).real
    internal_hz = f0*pop
    running_hz = f*pop
    assert abs(internal_hz - running_hz - off_hz) < 1e-8
    return {"f_Hz":f,"probability":pop,"internal_energy_over_h_Hz":internal_hz,
            "travelling_grating_work_over_h_Hz":running_hz,
            "edge_work_over_h_Hz":float(off_hz)}


def run(c):
    mu_p,mu_e = c["momentum_center_kHz"],c["energy_kernel_center_kHz"]
    w_p,w_e = c["momentum_width_kHz"],c["energy_kernel_width_kHz"]
    power = c["energy_drive_exponent"]
    scale = c["amplitude_ratio"]
    q,qerr = c["q_um_inverse"]
    hz = 1e3*mu_p[0]
    h = c["h_Js"]
    hbar = h/(2*math.pi)
    fpair = c["mirror_frequencies_kHz"]
    assert sum(fpair)/2 == mu_p[0]
    comparisons = {}
    for label,a,b in [("center",mu_p,mu_e),("width",w_p,w_e)]:
        comparisons[label] = {"energy_subtract_momentum_kHz":b[0]-a[0],
                              "error_sum_kHz":a[1]+b[1],
                              "quadrature_if_uncorrelated_kHz":math.hypot(a[1],b[1])}
    widths = {"rms":1.,"HWHM":math.sqrt(2*math.log(2)),"FWHM":math.sqrt(8*math.log(2))}
    mirror_results={}
    for convention,k in widths.items():
        by_port={}
        for name,mu,w in [("momentum_prediction",mu_p,w_p),("energy_fit",mu_e,w_e)]:
            corner=[gaussian_energy_ratio(x,y,fpair,k)
                    for x,y in itertools.product(edges(mu),edges(w))]
            by_port[name]={"central":gaussian_energy_ratio(mu[0],w[0],fpair,k),
                           "reported_error_box":[min(corner),max(corner)]}
        mirror_results[convention]=by_port
    fraction=c["illustrative_momentum_fraction"]
    tol=c["illustrative_closure_tolerance"]
    trial_energy_hz=hz*fraction
    depth=c["depth_Hz"]
    # The figures below test an exactly specified finite pulse, not a fit to the atomic cloud.
    twolevel = c["toy_pulse"]
    toy = [two_level_edge(hz,f,twolevel["matrix_element_fraction"]*depth,c["pulse_ms"]*1e-3)
           for f in twolevel["probe_Hz"]]
    # Multiplying the energy per particle and inversely rescaling the readout gain preserves observations.
    shape = np.array([1.,1.8,1.2])
    matched = [(s*shape)/(s*shape).sum() for s in c["SI_ratio_test"]]
    assert np.allclose(matched[0],matched[1])
    return {"two_role_comparison":comparisons,
            "prediction_from_momentum_mu_plusminus_one_width_kHz":[mu_p[0]-w_p[0],mu_p[0]+w_p[0]],
            "measured_energy_fit_mu_plusminus_one_width_kHz":[mu_e[0]-w_e[0],mu_e[0]+w_e[0]],
            "width_ratio_energy_over_momentum":w_e[0]/w_p[0],
            "width_ratio_box":[min(edges(w_e))/max(edges(w_p)),max(edges(w_e))/min(edges(w_p))],
            "mirror_extrapolation_from_fit_summaries":mirror_results,
            "amplitude_control":{"common_linear_response_prediction":scale**2,
                         "published_fit_translated":scale**power[0],
                         "fit_reported_error_box":[scale**x for x in edges(power)]},
            "optical_labels":{"photon_pair_momentum_kg_m_s":hbar*q*1e6,
                       "one_excitation_energy_J":h*hz,
                       "phase_speed_mm_s":2*math.pi*hz/(q*1e3),
                       "speed_box_mm_s":[2*math.pi*max(0,mu_p[0]-mu_p[1])/(q+qerr),
                                         2*math.pi*(mu_p[0]+mu_p[1])/(q-qerr)]},
            "pulse_budget_example":{"transferred_energy_over_h_Hz_if_impulse":trial_energy_hz,
                      "residual_allowance_over_h_Hz":tol*trial_energy_hz,
                      "edge_only_bound_over_h_Hz":2*depth,
                      "edge_quadrature_difference_allowed_if_trap_accounted":tol*trial_energy_hz/depth},
            "two_level_exact_edge_counterexample":toy,
            "indistinguishable_normalized_energy_spectra":[x.tolist() for x in matched]}


def equivalent(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source-archive",type=Path)
    parser.add_argument("--publication-pdf",type=Path)
    parser.add_argument("--check",action="store_true")
    a=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    checked_source(cfg,a.source_archive,a.publication_pdf)
    result=run(cfg)
    if a.check:
        assert equivalent(result,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3807 fitted cross-readout and finite pulse ledger reproduced")
    else:
        (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
