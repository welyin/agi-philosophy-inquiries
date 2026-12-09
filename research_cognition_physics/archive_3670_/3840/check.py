"""Signed spatial force-gradient prediction. SI internally; force output in aN."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import tarfile
import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent
I = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
MASS = I["source_mass_kg"] * I["target_mass_kg"]
Z = I["source_radius_m"] + I["target_radius_m"] + I["example_surface_gap_m"]
DRIVE = I["drive_peak_m"]
PHASE = np.cos(2 * np.pi * np.arange(128) / 128)
V, W = leggauss(32)
V, W = (V + 1) / 2, W / 2


def ellipsoid_force(x, z, ratio):
    """Exterior z-force divided by G M m, for a uniform source."""
    radius = I["source_radius_m"]
    a2 = (radius * ratio**(-1/3))**2
    c2 = (radius * ratio**(2/3))**2
    bterm = a2 + c2 - x*x - z*z
    constant = a2*c2 - x*x*c2 - z*z*a2
    assert np.all(constant < 0)
    lam = (-bterm + np.sqrt(bterm*bterm - 4*constant)) / 2
    scale = c2 + lam
    integral = (2 / np.sqrt(scale) *
                np.sum(W * V**2 / (scale[:, None] + (a2-c2)*V**2), axis=1))
    return 1.5 * z * integral


def signed_force(x, z, g, tilt=0., ratio=1., constant_force=0.):
    angle = math.radians(tilt)
    xs = x + DRIVE * math.sin(angle) * PHASE
    zs = z + DRIVE * math.cos(angle) * PHASE
    fz = g * MASS * ellipsoid_force(xs, zs, ratio)
    offset = constant_force * zs / np.hypot(xs, zs)
    return float(-2 * np.mean((fz + offset) * PHASE))


def cycle_pair(x, g, tilt=0., shift=0., ratio=1., constant_force=0.):
    return np.mean([signed_force(sign*x + shift, Z, g, tilt, ratio, constant_force)
                    for sign in (-1,1)])


def compute():
    g = I["G_vertical_fit"]
    thermal_psd = 4 * 2 * math.pi * I["FWHM_Hz"] * I["target_mass_kg"] * I["k_B_J_K"] * I["mode_T_K"]
    thermal_asd = math.sqrt(thermal_psd)
    dark = math.sqrt(2) * Z
    tonic = g*MASS/Z**2
    tilt = I["design"]["tilt_deg"]
    center = I["design"]["center_error_m"]
    h_axis = signed_force(0.,Z,g)
    sphere = ellipsoid_force(0*PHASE+dark, Z + DRIVE*PHASE, 1.)
    exact = (Z+DRIVE*PHASE) / (dark**2 + (Z+DRIVE*PHASE)**2)**1.5
    assert np.allclose(sphere,exact,rtol=1e-13,atol=0)
    for z in np.linspace(Z,Z*4,7):
        assert abs(signed_force(0,z,g,constant_force=tonic)-signed_force(0,z,g)) < 1e-28
    def metrics(value):
        duration = thermal_psd / value**2 / 3600
        return {"peak_aN":value*1e18, "thermal_hours_snr1":duration,
                "thermal_hours_snr3":9*duration}
    baseline = cycle_pair(dark,g)
    dark_alt = cycle_pair(dark,g,constant_force=tonic)
    diff = dark_alt-baseline
    negative = cycle_pair(2*Z,g)
    assert abs(negative / h_axis + 5**(-2.5)) < 2e-7
    assert abs(diff / h_axis + 1/(3*math.sqrt(3))) < 1e-6
    examples = []
    for ratio in I["design"]["shape_ratios"]:
        axial = signed_force(0,Z,g,ratio=ratio)
        # Every shape receives the same one-point axial calibration.
        examples.append({"axis_ratio":ratio,"projected_dark_aN_axially_rescaled":
                         cycle_pair(dark,g,ratio=ratio)*h_axis/axial*1e18})
    out = {
        "center_spacing_mm":1e3*Z, "dark_radius_mm":1e3*dark, "negative_peak_radius_mm":2e3*Z,
        "static_offset_D_aN":tonic*1e18,
        "axial_fit_calibration_aN":h_axis*1e18,
        "nominal_G_axial_aN":signed_force(0,Z,I["G_nominal"])*1e18,
        "dark_N_finite_drive_aN":baseline*1e18,
        "negative_lobe":metrics(negative),"dark_alternative_difference":metrics(diff),
        "thermal_force_asd_aN_sqrtHz":thermal_asd*1e18,
        "one_signed_window_thermal_sigma_aN":thermal_asd/(3600*I["design"]["exposure_hours"])**.5*1e18,
        "mean_thermal_occupation":1/math.expm1(I["h_J_s"]*I["f_Hz"]/(I["k_B_J_K"]*I["mode_T_K"])),
        "height_drift_only_dark_aN": [signed_force(dark,Z + delta*I["design"]["height_shift_m"],g)*1e18 for delta in (-1,1)],
        "offset_visibility_axis_tilted_aN": (signed_force(0,Z,g,tilt,constant_force=tonic) - signed_force(0,Z,g,tilt))*1e18,
        "dark_tilt_single_aN":signed_force(dark,Z,g,tilt)*1e18,
        "dark_tilt_pair_aN":cycle_pair(dark,g,tilt)*1e18,
        "dark_tilt_plus_center_error_pair_aN":cycle_pair(dark,g,tilt,center)*1e18,
        "uniform_ellipsoid_designs":examples}
    return out


def compare(actual, saved):
    if isinstance(actual,dict):
        assert actual.keys()==saved.keys()
        for key,value in actual.items():
            compare(value,saved[key])
    elif isinstance(actual,list):
        assert len(actual)==len(saved)
        for value,previous in zip(actual,saved):
            compare(value,previous)
    else:
        assert math.isclose(actual,saved,rel_tol=3e-8,abs_tol=1e-10),(actual,saved)


def check_source(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == I["source_sha256"]
    with tarfile.open(path) as archive:
        tex = archive.extractfile("name.tex").read().decode()
        for value in ("86.6", "1.26", "2138.863", "3.67", "7.26", "0.29", "367"):
            assert value in tex
        assert "anc/si.pdf" in archive.getnames()
        assert not any(name.endswith((".csv",".h5",".xlsx",".npy",".dat")) for name in archive.getnames())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-tar", type=Path)
    args = parser.parse_args()
    if args.source_tar:
        check_source(args.source_tar)
    result = compute()
    dest = HERE / "results.json"
    if args.check:
        compare(result,json.loads(dest.read_text(encoding="utf8")))
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3840 signed gradient and finite drive verified")
