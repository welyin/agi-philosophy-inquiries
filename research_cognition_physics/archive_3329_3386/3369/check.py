"""Independent transfer, interface density and finite-band checks of a scalar layer."""

import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
SX = np.array([[0., 1.], [1., 0.]], dtype=complex)
SY = np.array([[0., -1j], [1j, 0.]], dtype=complex)
SZ = np.diag([1., -1.])
UNIT = np.eye(2)


def sinc(z):
    return cmath.sin(z)/z if abs(z) > 1e-8 else 1-z*z/6


def slab(energy, angle, azimuth, height, width, y_scale=1.):
    qx = energy*math.sin(angle)*math.cos(azimuth)
    qy = y_scale*energy*math.sin(angle)*math.sin(azimuth)
    normal = energy-height
    generator = 1j*normal*SZ + qx*SY - qy*SX
    argument = width*cmath.sqrt(normal**2-qx**2-qy**2)
    return cmath.cos(argument)*UNIT + width*sinc(argument)*generator


def plate(energy, angle_deg, azimuth_deg, layers):
    angle, azimuth = math.radians(angle_deg), math.radians(azimuth_deg)
    c, s = math.cos(angle/2), math.sin(angle/2)
    phase = cmath.exp(1j*azimuth)
    modes = np.array([[c, s], [phase*s, phase*c]])
    steps = [slab(energy, angle, azimuth, *layer) for layer in layers]
    transfer = UNIT.copy()
    for step in steps:
        transfer = step@transfer
    assert np.allclose(transfer.conj().T@SZ@transfer, SZ, rtol=0, atol=3e-12)
    B = np.linalg.solve(modes, transfer@modes)
    r, t = -B[1, 0]/B[1, 1], 1/B[1, 1]
    reflected, transmitted = abs(r)**2, abs(t)**2
    assert abs(reflected + transmitted - 1) < 3e-12
    wave = modes@np.array([1., r])
    contact_impulses = []
    for step, (height, width, y_scale) in zip(steps, layers):
        # Interior y couplings in the counterexample also transfer longitudinal
        # momentum at their two edges; include their full potential matrix.
        qy = energy*math.sin(angle)*math.sin(azimuth)
        potential = height*UNIT + (y_scale-1)*qy*SY
        incoming_face = float(np.vdot(wave, potential@wave).real)
        wave = step@wave
        outgoing_face = float(np.vdot(wave, potential@wave).real)
        contact_impulses.extend([incoming_face/math.cos(angle), -outgoing_face/math.cos(angle)])
    impulse = 2*energy*math.cos(angle)*reflected
    assert np.allclose(wave, t*modes[:, 0], rtol=0, atol=2e-12)
    assert abs(sum(contact_impulses)-impulse) < 4e-12
    thickness = sum(layer[1] for layer in layers)
    excess_phase = cmath.phase(t*cmath.exp(-1j*energy*math.cos(angle)*thickness))
    return {"energy_T": transmitted, "R": reflected, "phase_vs_free_rad": excess_phase,
            "source_impulse_hbar_over_b": impulse, "face_impulses_hbar_over_b": contact_impulses}


def scalar_transmission(e, theta, area):
    q = cmath.sqrt((e-area)**2 - (e*math.sin(theta))**2)
    return 1/(1+(area*math.tan(theta)*abs(sinc(q)))**2)


def band(cfg, sign):
    theta_low = math.radians(cfg["angle_center_deg"]-cfg["angle_halfwidth_deg"])
    theta_high = math.radians(cfg["angle_center_deg"]+cfg["angle_halfwidth_deg"])
    e_low, e_high = [cfg["energy_center"] + w*cfg["energy_halfwidth"] for w in (-1, 1)]
    a_low, a_high = [cfg["area_center"] + w*cfg["area_halfwidth"] for w in (-1, 1)]
    # q^2 = |area|^2 - 2 sign*|area|*e + e^2*cos^2(theta).
    mix = sorted([-2*sign*a_low*e_low, -2*sign*a_high*e_high])
    q_low = math.sqrt(a_low**2+mix[0]+(e_low*math.cos(theta_high))**2)
    q_high = math.sqrt(a_high**2+mix[1]+(e_high*math.cos(theta_low))**2)
    assert 0 < q_low < q_high < math.pi
    min_b = a_low*math.tan(theta_low)*sinc(q_high).real
    max_b = a_high*math.tan(theta_high)*sinc(q_low).real
    lo, hi = 1/(1+max_b**2), 1/(1+min_b**2)
    transverse = e_high*math.sin(theta_high)
    cond = (1+math.sin(theta_high))/math.cos(theta_high)
    profile = 4*cond*transverse*math.exp(transverse)*cfg["cumulative_profile_area_tolerance_equal_total"]
    extra = profile+cfg["absolute_flux_readout_tolerance"]
    return {"rectangular_T_range": [lo, hi], "profile_error": profile,
            "including_profile_and_readout": [max(0., lo-extra), min(1., hi+extra)]}


def run(cfg):
    e, a = cfg["energy_center"], cfg["area_center"]
    representative = {}
    for sign, name in [(1, "positive"), (-1, "negative")]:
        rows = {}
        for deg in [0, cfg["second_angle_deg"], cfg["angle_center_deg"]]:
            sample = plate(e, deg, 0, [(sign*a, 1., 1.)])
            for az in cfg["azimuths_deg"]:
                other = plate(e, deg, az, [(sign*a, 1., 1.)])
                assert abs(other["energy_T"]-sample["energy_T"]) < 3e-14
            assert abs(sample["energy_T"]-scalar_transmission(e,math.radians(deg),sign*a)) < 3e-14
            rows[str(deg)] = sample
        representative[name] = {"angles_deg": rows, "finite_band": band(cfg, sign)}
    assert (representative["positive"]["finite_band"]["including_profile_and_readout"][1] <
            representative["negative"]["finite_band"]["including_profile_and_readout"][0])
    split = [(cfg["two_step_height"], .5, 1.), (-cfg["two_step_height"], .5, 1.)]
    balanced = {str(val): {str(deg): plate(val, deg, 0, split) for deg in (0, 45)}
                for val in (e,cfg["two_step_second_energy"])}
    anisotropic = {str(az): plate(e,45,az,[(a,1.,cfg["interior_transverse_y_velocity_factor_counterexample"])])
                   for az in cfg["azimuths_deg"]}
    scalar_grazing = plate(1., 30, 0, [(1.5,1.,1.)])
    scalar_evanescent = plate(1., 30, 0, [(1.,1.,1.)])
    for height, data in [(1.5, scalar_grazing), (1., scalar_evanescent)]:
        assert abs(data["energy_T"]-scalar_transmission(1., math.pi/6,height)) < 1e-13
    limit = scalar_transmission(1e-9,math.pi/4,a)
    assert abs(limit-.5) < 1e-8
    support = cfg["moving_support"]
    mass, width = support["mass_in_hbar_over_vb"], support["initial_rms_position_b"]
    p_rms = .5/width
    e_max = e+cfg["energy_halfwidth"]
    recoil = 2*e_max  # safe for reflection in any incident direction
    example = cfg["empirical_acoustic_normal"]
    intensities = [amp**2 for amp in example["pressure_amplitude_ratios"]]
    return {"signed_scalar_layers": representative, "zero_area_opposite_half_layers": balanced,
            "tangential_velocity_counterexample": anisotropic, "near_internal_threshold_T": scalar_grazing["energy_T"],
            "evanescent_T": scalar_evanescent["energy_T"], "thin_layer_45deg_T": limit,
            "support_max_quasistatic_scales": {"initial_p_rms_hbar_over_b": p_rms,
              "max_rest_recoil_energy_hbar_v_over_b": recoil**2/(2*mass),
              "max_rms_doppler_energy_hbar_v_over_b": recoil*p_rms/mass,
              "rms_free_motion_over_timing_window_b": p_rms*support["window_b_over_v"]/mass},
            "real_2D_acoustic_same_leads_inferred_normal_intensity_ratios": intensities,
            "acoustic_outside_linear_band_inferred_normal_intensity_ratio": example["out_of_linear_band_amplitude_ratio"]**2}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a, list):
        assert len(a)==len(b)
        for x, y in zip(a,b):
            compare(x,y)
    else:
        assert math.isclose(a,b,rel_tol=2e-10,abs_tol=4e-12),(a,b)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    cfg = json.loads((BASE/"inputs.json").read_text(encoding="utf8"))
    result = run(cfg)
    target = BASE/"results.json"
    if args.check:
        compare(result,json.loads(target.read_text(encoding="utf8")))
        print("3369 scalar gates, held-out angles, face impulse and finite bands verified")
    else:
        target.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
