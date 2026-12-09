"""Filled-sea transverse poles and their force on the internal charge centers."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def soft(moments, hopping, lam):
    i0, i1, i2 = moments
    s = lam**2
    electric = 2*i0/3 + (s-1/3)*i1
    mismatch = (s-1/3)*i1 + ((s-1)**2-4/3)*i2
    magnetic = electric + mismatch
    de = 2*lam*i1
    dm = de + 2*lam*(i1+2*(s-1)*i2)
    velocity = hopping*math.sqrt(magnetic/electric)
    slope = velocity*(dm/magnetic-de/electric)/2
    log_width_slope = (dm/magnetic+de/electric)/2
    return dict(electric=electric/hopping, magnetic=magnetic*hopping,
                velocity=velocity, slope=slope, log_width_slope=log_width_slope)


def finite_pole(hopping, masses, lam, q, order):
    """All particle-hole transitions and the physical finite-ring contact term."""
    points = (np.arange(order//2)+.5)*2*math.pi/order
    sy = np.sin(points[:, None]/2)**2
    syz = sy + sy.T
    sin_y_sq = np.sin(points[:, None])**2
    g = 1+(lam**2-1)*sy
    dg = 2*lam*sy
    cos_y = 1-2*sy
    volume = len(points)**3
    rows = []
    k0 = dk0 = 0.
    for mass in masses:
        mu = mass/hopping
        shape = (len(points),)*3
        scale_sq, weight, dweight = [np.empty(shape) for _ in range(3)]
        for ix, x in enumerate(points):
            sx = math.sin(x/2)**2
            e = np.sqrt(mu**2 + 4*(sx+syz))
            plus = np.sqrt(mu**2+4*(math.sin((x+q/2)/2)**2+syz))
            minus = np.sqrt(mu**2+4*(math.sin((x-q/2)/2)**2+syz))
            total = plus+minus
            product = plus*minus
            shared = 4*(sx-math.sin(q/4)**2)
            cross = mu**2+4*syz+shared*math.cos(lam*q/2)
            dcross = -shared*(q/2)*math.sin(lam*q/2)
            geom = 1+cross/product
            w = 4*(g*geom-2*sin_y_sq/product)/total
            dw = 4*(dg*geom+g*dcross/product)/total
            k0 += np.sum(4*(g-cos_y)/e-w)/volume
            dk0 += np.sum(4*dg/e-dw)/volume
            scale_sq[ix], weight[ix], dweight[ix] = total**2, w/volume, dw/volume
        rows.append((scale_sq, weight, dweight))

    threshold_sq = min(np.min(s) for s, _, _ in rows)
    # Below threshold K(u)=K(0)-u sum w/(s-u), u=(omega/J)^2.
    u = q*q
    for _ in range(7):
        assert 0 < u < threshold_sq
        value, derivative, spatial = k0, 0., dk0
        for scale_sq, weight, dweight in rows:
            inverse = 1/(scale_sq-u)
            value -= u*np.sum(weight*inverse)
            derivative -= np.sum(weight*scale_sq*inverse**2)
            spatial -= u*np.sum(dweight*inverse)
        if abs(value) < 3e-14:
            break
        u -= value/derivative
    assert abs(value) < 3e-14 and derivative < 0
    omega = hopping*math.sqrt(u)
    slope = -hopping*spatial/(2*math.sqrt(u)*derivative)
    return dict(q=q, omega=omega, phase_speed=omega/q,
                force_plus_one=-slope, continuum_edge=hopping*math.sqrt(threshold_sq),
                kernel_at_zero_frequency=hopping*k0)


def analyze():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    source = json.loads((HERE/cfg["moments_from"]).read_bytes())
    earlier = json.loads((HERE/"../3510/independent_inputs.json").read_bytes())
    assert earlier["masses"] == cfg["masses"] and earlier["hoppings"] == cfg["hoppings"]
    order = cfg["spatial_period"]
    modes = [2*math.pi*n/order for n in cfg["transverse_mode_indices"]]
    result = []
    for row in source:
        j = row["J"]
        moments = np.sum(row["per_flavor_moments"], axis=0)
        lam = row["three_species_lambda"]
        state = soft(moments, j, lam)
        assert abs(state["velocity"]-j) < 1e-12
        q = modes[0]
        omega = q*j
        dw = q*state["slope"]
        width = state["log_width_slope"]
        step = cfg["collective_displacement"]
        next_state = soft(moments, j, lam+step)
        minus_state = soft(moments, j, lam-step)
        # Gapped matter and other ports are kept in their reference state.
        thermal_coeff = -(math.pi**2/15)*state["slope"]/j**4
        finite = [finite_pole(j, cfg["masses"], lam, wave, order) for wave in modes]
        assert all(0 < r["omega"] < r["continuum_edge"] and r["force_plus_one"] < 0
                   for r in finite)
        dl = cfg["force_check_step"]
        upper = finite_pole(j, cfg["masses"], lam+dl, modes[0], order)
        lower = finite_pole(j, cfg["masses"], lam-dl, modes[0], order)
        frequency_difference_force = -(upper["omega"]-lower["omega"])/(2*dl)
        assert abs(frequency_difference_force-finite[0]["force_plus_one"]) < 2e-8
        shift = finite[0]["force_plus_one"]/cfg["calibrated_total_collective_stiffness"]
        result.append(dict(J=j, matched_lambda=lam, soft=state, soft_q=q,
            soft_frequency=omega, force_plus_one=-dw, force_on_separation_plus_one=2*dw,
            force_plus_minus_coherence_difference=-math.sqrt(2)*omega*width,
            soft_quadrature_offdiagonal_force_02=-omega*width/math.sqrt(2),
            fixed_charge_force_per_stored_energy=width-state["slope"]/j,
            fixed_flux_force_per_stored_energy=-(width+state["slope"]/j),
            soft_work_plus_one_over_positive_step=q*(next_state["velocity"]-j),
            soft_work_plus_one_over_symmetric_steps=q*(next_state["velocity"]-minus_state["velocity"]),
            thermal_force_density_over_T4=thermal_coeff,
            soft_thermal_density_example=thermal_coeff*cfg["low_temperature"]**4,
            linear_displacement_per_added_first_mode_quantum=shift,
            linear_frequency_shift_of_second_mode=-finite[1]["force_plus_one"]*shift,
            force_from_two_independent_finite_box_spectra=frequency_difference_force,
            finite=finite))
    return result


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, abs_tol=4e-11, rel_tol=1e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = analyze()
    path = HERE/"results.json"
    if args.check:
        assert close(values, json.loads(path.read_bytes())), "3513 results mismatch"
        print("3513 check passed")
    else:
        path.write_text(json.dumps(values, indent=2)+"\n", encoding="utf8")
