"""Project one common leptonic map onto photon bins and finite electron recoil bins."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def inventory(h):
    h2, h3 = h @ h, h @ h @ h
    a = h[0, 0].real
    t, s = np.trace(h).real, np.trace(h2).real
    d, k = h2[0, 0].real, h3[0, 0].real/a
    determinant = a*k - t*d + (t*t-s)*a/2
    eig, vectors = np.linalg.eigh(h)
    assert eig[0] > -1e-13 and eig[-1] < 1+1e-13
    assert abs(np.linalg.det(h)-determinant) < 2e-13
    assert d*d/(a*a) < k+1e-13 and k <= d/a+1e-13
    # Explicit light and heavy amplitudes with orthonormal joint charged rows.
    light = (vectors * np.sqrt(np.maximum(eig, 0))) @ vectors.conj().T
    heavy = (vectors * np.sqrt(np.maximum(1-eig, 0))) @ vectors.conj().T
    assert np.allclose(light@light.conj().T+heavy@heavy.conj().T, np.eye(3))
    for n in (light, np.hstack((light,light))/math.sqrt(2)):
        c = n.conj().T@n
        b = np.outer(n[0].conj(), n[0])
        state = n[0].conj()/math.sqrt(a)
        assert np.isclose(np.trace(c@c), s)
        assert np.isclose(np.trace(b@b), a*a)
        assert np.isclose(np.trace(b@c), d)
        assert np.isclose(np.vdot(c@state, c@state), k)
        assert np.isclose(np.vdot(b@state, c@state), d)
    return {"trace":t, "trace2":s, "a":a, "D":d, "K":k, "det":determinant,
            "eigenvalues":eig.tolist(),"rank":int(sum(eig>1e-10))}


def recoil_row(y, width, ratio, gr):
    gl = gr-0.5
    return [1.0, 2*gl-ratio*gr*y,
            gl*gl+gr*gr*((1-y)**2+width*width/3)-ratio*gl*gr*y]


def same_reflection_circuit(h):
    eigenvalues, vectors = np.linalg.eigh(h)
    n = (vectors*np.sqrt(np.maximum(eigenvalues,0)))@vectors.conj().T
    defect = (vectors*np.sqrt(1-eigenvalues))@vectors.conj().T
    gate = np.block([[defect,n],[n,-defect]])
    assert np.allclose(gate@gate,np.eye(6))
    assert np.allclose(gate,gate.conj().T)
    starts = np.eye(6)[:, :3]
    histories = []
    for step in range(3):
        starts = gate@starts
        if step%2 == 0:
            starts[:3] = 0
        else:
            starts[3:] = 0
        histories.append(np.sum(np.abs(starts)**2,axis=0))
    counts = np.array(histories)
    obs = inventory(h)
    assert np.allclose(counts[:,0], [obs["a"],obs["D"],obs["a"]*obs["K"]])
    assert np.allclose(counts[:2].mean(axis=1),[obs["trace"]/3,obs["trace2"]/3])
    failure_at_step = -np.diff(np.vstack((np.ones((1,3)),counts)),axis=0)
    assert np.allclose(failure_at_step.sum(axis=0)+counts[-1],np.ones(3))
    return {"e_start_all_launch_nested_receipts":counts[:,0].tolist(),
            "uniform_start_all_launch_first_two":counts[:2].mean(axis=1).tolist(),
            "e_first_failure_per_window":failure_at_step[:,0].tolist()}


def analyse_recoil(config, examples):
    output = []
    y = config["bin_centres_y"]
    width = config["half_width_y"]
    gr = config["gR"]
    for energy in config["beam_energy_MeV"]:
        ratio = config["me_MeV"]/energy
        assert max(y)+width < 2/(2+ratio) and min(y)>width
        design = np.array([recoil_row(m, width, ratio, gr) for m in y])
        probe = np.array(recoil_row(config["fourth_centre_y"],width,ratio,gr))
        prediction_weights = np.linalg.solve(design.T,probe)
        null_weights = np.linalg.solve(design.T,[-1,1,0])
        spectrum = []
        for candidate in examples:
            true = np.array([candidate["a"]**2,candidate["D"],candidate["K"]])
            bins = design@true
            inferred = np.linalg.solve(design,bins)
            assert np.max(abs(inferred-true)) < 1e-10
            assert np.isclose(bins@prediction_weights, probe@true)
            assert np.isclose(bins@null_weights,candidate["D"]-candidate["a"]**2)
            spectrum.append({"calibration_bins":bins.tolist(),"fourth_bin":probe@true})
        norm = float(np.linalg.norm(null_weights,ord=1))
        output.append({"energy_MeV":energy,"y_max":2/(2+ratio),
                       "contrast_weights_D_minus_a2":null_weights.tolist(),
                       "contrast_absolute_error_amplification":norm,
                       "max_bin_error_for_half_of_0p08_null_signal":.04/norm,
                       "fourth_bin_weights":prediction_weights.tolist(),
                       "cases":spectrum})
    return output


def calculate(settings):
    cfg = settings["benchmarks"]
    a, x = cfg["diagonal"], cfg["off_diagonal"]
    matrices = []
    for parity in (1,-1):
        matrices.append(np.array([[a,x,x],[x,a,parity*x],[x,parity*x,a]]))
    examples = [inventory(matrix) for matrix in matrices]
    assert np.array_equal(np.abs(matrices[0]),np.abs(matrices[1]))
    for name in ("trace","trace2","a","D"):
        assert examples[0][name] == examples[1][name]
    assert (examples[0]["rank"],examples[1]["rank"]) == (3,2)
    assert np.isclose(examples[0]["K"]-examples[1]["K"],4*x**3/a)
    first = a*np.eye(3)
    second = first.copy()
    first[0,1] = first[1,0] = x
    second[1,2] = second[2,1] = x
    fixed_widths = [inventory(first),inventory(second)]
    assert np.isclose(fixed_widths[0]["D"]-fixed_widths[1]["D"],x*x)
    probe = np.array([[.55, .05j, .02+.09j],[-.05j,.33,-.07+.03j],[.02-.09j,-.07-.03j,.65]])
    inventory(probe)
    experiment = settings["opal"]
    measured_sigma = ((experiment["selected"]-experiment["background"])/
                      (experiment["luminosity_pb_inverse"]*experiment["efficiency"]))
    assert abs(measured_sigma-experiment["sigma_pb"])<.02
    f, nu = experiment["fW"], experiment["Nnu"]
    rho = experiment["rho"]
    f_fixed = f+rho*experiment["fW_stat"]/experiment["Nnu_stat"]*(3-nu)
    nu_fixed = nu+rho*experiment["Nnu_stat"]/experiment["fW_stat"]*(1-f)
    assert abs(f_fixed-experiment["fW_fixed_Nnu"])<.015
    assert abs(nu_fixed-experiment["Nnu_fixed_fW"])<.015
    return {"round":2616, "OPAL_cross_section_from_rounded_inputs_pb":measured_sigma,
            "OPAL_local_gaussian_stat_width_crosscheck_only":{"f_given_N3":f_fixed,
                    "N_given_f1":nu_fixed},"same_widths_different_interference":fixed_widths,
            "same_widths_all_CC_moduli_entire_LEP_spectrum_different_rank":examples,
            "fixed_circuit_six_addresses":[same_reflection_circuit(h) for h in matrices],
            "six_thousand_trials_misclassification_Hoeffding":math.exp(-2*6000*.016**2),
            "recoil_forecast_not_experimental_fit":analyse_recoil(cfg,examples)}


def canonical(value):
    if isinstance(value, dict):
        return {k:canonical(v) for k,v in value.items()}
    if isinstance(value,list):
        return [canonical(v) for v in value]
    if isinstance(value,(np.floating,float)):
        result=round(float(value),9)
        return result if result else 0.0
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    config = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    payload = json.dumps(canonical(calculate(config)),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    output = HERE/"results.json"
    if args.check:
        if payload != output.read_text(encoding="utf-8"):
            raise SystemExit("2616 primary mismatch")
    else:
        output.write_text(payload,encoding="utf-8")
    print("2616 primary",hashlib.sha256(payload.encode()).hexdigest()[:12])
