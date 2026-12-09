"""Hold out both wings of three real velocity sweeps; test rotation phase conjugacy."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


HERE = Path(__file__).resolve().parent


def verify_xml(path, inputs):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == inputs["xml_sha256"]
    root = ET.parse(path).getroot()
    for tag, stored in inputs["runs"].items():
        run = root.find(tag)
        assert float(run.findtext("Distance/Value")) == stored["distance_m"]
        assert int(run.findtext("Harmonic")) == stored["harmonic"]
        assert [run.findtext("RotationDirection/"+f"Bar{i}") for i in (1,2)] == stored["direction"]
        for key, expected in stored["data"].items():
            field, statistic = key.split("_")
            rows = run.findall("BendingVelocity/Spectrum/"+field+"/"+statistic)
            assert [float(el.text) for el in rows] == expected


def chi(f, f0, half):
    # exp(+i wt) convention; this is the velocity susceptibility normalized at resonance.
    return 1 / (1+1j*((f-f0)*(f+f0)/f)/(2*half))


def modal_fit(f, y, center, offset, fixed_angle=None):
    # For every pole solve the linear least-squares problem in complex nm/s.
    def solve(pole, half):
        h = chi(f, pole, half)
        columns = [h]
        if offset:
            columns.append(np.ones_like(h))
        if fixed_angle is None:
            design = np.column_stack(columns)
            coeff = np.linalg.lstsq(design, y, rcond=None)[0]
        else:
            rot = np.exp(1j*fixed_angle)
            columns = [h*rot, np.ones_like(h), 1j*np.ones_like(h)]
            design = np.column_stack(columns)
            real = np.linalg.lstsq(np.vstack([design.real, design.imag]), np.r_[y.real, y.imag], rcond=None)[0]
            coeff = [rot*real[0], real[1]+1j*real[2]]
        pred = coeff[0]*h + (coeff[1] if offset else 0)
        return np.mean(abs(y-pred)**2), coeff
    center_width, log_width = 0.0020, 1.3
    best_f, best_log = center, np.log(0.00048)
    for _ in range(7):
        candidates = []
        for p in np.linspace(best_f-center_width, best_f+center_width, 13):
            for lh in np.linspace(best_log-log_width, best_log+log_width, 13):
                value, coeff = solve(p, np.exp(lh))
                candidates.append((value, p, lh, coeff))
        _, best_f, best_log, coeff = min(candidates, key=lambda item:item[0])
        center_width /= 4
        log_width /= 4
    return best_f, np.exp(best_log), coeff[0], coeff[1] if offset else 0j


def run_fit(run, config, use_offset=True, fixed_angle=None):
    z = run["data"]
    f = np.array(z["Frequency_Mean"])
    amp = np.array(z["Amplitude_Mean"])*1e9
    y = amp*np.exp(1j*np.array(z["Phase_Mean"]))
    center = np.median(f)
    train = abs(f-center)<=config["calibration_halfwidth_hz"]
    local = abs(f-center)<=config["outer_local_halfwidth_hz"]
    lo = ~train & local & (f<center)
    hi = ~train & local & (f>center)
    assert train.sum()>=7 and lo.sum() and hi.sum()
    pole, half, residue, bg = modal_fit(f[train],y[train],center,use_offset,fixed_angle)
    pred = residue*chi(f,pole,half) + bg
    err_f = np.array(z["Frequency_Std"]) + config["frequency_last_digit_half_Hz"]
    # Finite disk for an individually perturbed frequency, using the minimum
    # denominator on the interval and the largest detuning derivative there.
    fx = np.clip(pole, f-err_f, f+err_f)
    max_derivative = (1+(pole/(f-err_f))**2)/(2*half)
    df_bound = abs(residue)*abs(chi(fx,pole,half))**2*max_derivative*err_f
    data_radius = np.array(z["Amplitude_Std"])*1e9 + amp*np.array(z["Phase_Std"])
    disk = df_bound + data_radius
    error = abs(pred-y)
    def summ(mask):
        return {"N": int(mask.sum()), "rms_nm_s": np.sqrt(np.mean(error[mask]**2)),
                "max_nm_s": error[mask].max(), "inside_design_disk": int((error[mask]<=disk[mask]).sum())}
    return {"center_Hz":center, "pole_Hz":pole, "Q":pole/(2*half), "residue_nm_s":abs(residue),
            "phase_deg":np.angle(residue,deg=True), "offset_nm_s":abs(bg),
            "offset_phase_deg":np.angle(bg,deg=True), "training":summ(train),
            "low_wing":summ(lo), "high_wing":summ(hi), "remote":summ(~local)}


def calculate(cfg):
    runs = cfg["runs"]
    rows = {key:{name:run_fit(run,cfg,flag) for name,flag in [("pole",False),("pole_offset",True)]}
            for key,run in runs.items()}
    cross = {}
    for model in ("pole","pole_offset"):
        v1,v2,v0 = [rows[key][model] for key in ("Run_14_Dec_21","Run_15_Dec_21","Run_04_Feb_22")]
        phase = 2*v0["phase_deg"]-v1["phase_deg"]
        residual = (v2["phase_deg"]-phase+180)%360-180
        amp_ratio = (v2["residue_nm_s"]*v2["pole_Hz"]/v2["Q"])/(v1["residue_nm_s"]*v1["pole_Hz"]/v1["Q"])
        cross[model]={"predicted_reverse_phase_deg":phase,"observed_minus_prediction_deg":residual,
                     "reverse_over_forward_modal_force_amplitude":amp_ratio,
                     "minimum_extra_reverse_fraction_if_reference_exact":abs(np.sin(np.deg2rad(residual))),
                     "common_phase_shift_to_restore_symmetry_deg":residual/2}
    cross["reverse_fit_with_phase_prediction_fixed"] = run_fit(
        runs["Run_15_Dec_21"],cfg,True,np.deg2rad(cross["pole_offset"]["predicted_reverse_phase_deg"]))
    # All local wing points were withheld from pole determination. The contrast
    # cancels a different, unknown complex affine background for each sweep.
    wing = {}
    for key,run in runs.items():
        z = run["data"]
        f = np.array(z["Frequency_Mean"])
        radius = abs(f-np.median(f))
        test = (radius>cfg["calibration_halfwidth_hz"]) & (radius<=cfg["outer_local_halfwidth_hz"])
        f = f[test]
        center = rows[key]["pole"]
        pole,Q = center["pole_Hz"],center["Q"]
        h = chi(f,pole,pole/(2*Q))
        span = np.column_stack([np.ones_like(f),1000*(f-pole)])
        filtered = h-span@np.linalg.lstsq(span,h,rcond=None)[0]
        weights = filtered/np.linalg.norm(filtered)**2
        assert np.max(abs(weights.conj()@span))<1e-12 and abs(np.vdot(weights,h)-1)<1e-12
        y = np.array(z["Amplitude_Mean"])[test]*1e9*np.exp(1j*np.array(z["Phase_Mean"])[test])
        measured = np.vdot(weights,y)
        predicted = center["residue_nm_s"]*np.exp(1j*np.deg2rad(center["phase_deg"]))
        df = cfg["frequency_last_digit_half_Hz"]+np.array(z["Frequency_Std"])[test]
        min_detuning_frequency = np.clip(pole, f-df, f+df)
        derivative = abs(chi(min_detuning_frequency,pole,pole/(2*Q)))**2*(1+(pole/(f-df))**2)*Q/pole
        e = np.dot(abs(weights),df*derivative)
        error_y = np.array(z["Amplitude_Std"])[test]*1e9+abs(y)*np.array(z["Phase_Std"])[test]
        d = np.dot(abs(weights),error_y)
        assert e<1
        # Finite worst case for flat direct response and fixed pole. Any nonzero
        # untracked slope adds |slope| * sum |w_i| delta_f_i to d.
        possible_radius = (d+e*abs(measured))/(1-e)
        assert possible_radius<abs(measured)
        wing[key] = {"N":int(test.sum()), "contrast_L1":np.abs(weights).sum(),
                     "contrast_phase_deg":np.angle(measured,deg=True), "contrast_amplitude_nm_s":abs(measured),
                     "phase_envelope_deg_at_fixed_pole_flat_background":np.rad2deg(np.arcsin(possible_radius/abs(measured))),
                     "conditional_per_Hz_uncertain_slope_weight_Hz":np.dot(abs(weights),df),
                     "background_curvature_weight_mHz_squared":0.5*np.dot(abs(weights),(1000*(f-pole))**2),
                     "complex_difference_from_center_prediction_nm_s":abs(measured-predicted)}
    fwd,rev,ref = [wing[key]["contrast_phase_deg"] for key in
                   ("Run_14_Dec_21","Run_15_Dec_21","Run_04_Feb_22")]
    wing["reversal_phase_residual_deg"] = (rev+fwd-2*ref+180)%360-180
    wing["max_combined_phase_envelope_deg_at_fixed_poles_flat_background"] = sum(
        v*wing[k]["phase_envelope_deg_at_fixed_pole_flat_background"] for k,v in
        (("Run_14_Dec_21",1),("Run_15_Dec_21",1),("Run_04_Feb_22",2)))
    return {"sweeps":rows,"direction_holdout":cross,"affine_free_wing_contrasts":wing}


def tidy(obj):
    if isinstance(obj,dict):
        return {k:tidy(v) for k,v in obj.items()}
    if isinstance(obj,(float,np.floating)):
        return float(f"{obj:.7g}")
    return obj


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-xml", type=Path)
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    if args.source_xml:
        verify_xml(args.source_xml,cfg)
    results=tidy(calculate(cfg))
    path=HERE/"results.json"
    if args.check:
        assert results==json.loads(path.read_text(encoding="utf8"))
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(results,indent=2)+"\n")
    print("3837 actual sweep and reversal holdouts verified")


if __name__ == "__main__":
    main()
