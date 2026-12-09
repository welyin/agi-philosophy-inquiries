"""Finite-band, finite-time current preparation on the original eight-orbital box."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def matrices():
    ident = np.eye(2)
    x = np.array([[0,1],[1,0]])
    y = np.array([[0,-1j],[1j,0]])
    z = np.diag([1,-1])
    tensor = lambda a,b,c: np.kron(np.kron(a,b),c)
    def fermion(s):
        return [tensor(*([z]*i+[s]+[ident]*(2-i))) for i in range(3)]
    return fermion(x), fermion(y), tensor(z,z,z)


def calc(data):
    main, old = load(data["main"]), load(data["band"])
    band, mass = old["minimum_hopping_MeV"], old["reference_electron_mass_MeV"]
    hb = main["hbar_MeV_s"]
    q = 2*math.asin(mass/(2*band))
    pack = data["packet"]
    r = pack["initial_lattice_chord_radius_over_m"]
    eps = pack["max_fraction_wrong_pairs"]
    d0 = 2*math.asin(r*mass/(2*band))
    emax = math.hypot(1,1+r)
    cmin = (1-r*(1+r))/(math.hypot(1,r)*emax)
    vmin = (band/mass)*math.sin(q-d0)/emax
    ideal = 2*cmin*vmin
    read_error = 2/pack["uniform_read_window_in_hbar_over_m"]
    finite = (1-eps)*ideal - 2*eps - read_error
    ramp_error = 4*pack["monotone_kick_duration_in_hbar_over_m"]
    q_taste_lower = (1-eps)*ideal/2 - 2*eps-read_error-ramp_error

    ax, et, beta = matrices()
    eye = np.eye(8)
    taste_p = (eye+1j*et[0]@et[1])/2
    gamma5 = -1j*ax[0]@ax[1]@ax[2]
    def band_state(k):
        sine = band*np.sin(k)
        edge = 2*band*np.sin(k/2)**2
        energy = np.linalg.norm(np.r_[mass,sine,edge])
        h = mass*beta + sum(a*s+b*e for a,b,s,e in zip(ax,et,sine,edge))
        return h/energy, energy
    rows = []
    differences = []
    for coords in pack["geometry_points_k_chord_over_m"]:
        k = 2*np.arcsin(mass*np.asarray(coords)/(2*band))
        h0, _ = band_state(k)
        p0 = (eye+h0)/2
        vx = math.cos(k[0])*ax[0]+math.sin(k[0])*et[0]
        vp = p0@vx@(eye-p0)@vx@p0
        differences.append(np.linalg.norm(vp-vp.trace()*p0/4))
        plusminus = []
        for sign in (1,-1):
            k1 = k + [0,0,sign*q]
            h1, e1 = band_state(k1)
            p = (eye+h1)/2
            delta = (p@h0@p + (eye-p)@h0@(eye-p))/4
            current = math.cos(k1[2])*ax[2] + math.sin(k1[2])*et[2]
            signal = np.trace(delta@current).real
            predicted = (np.trace(h1@h0)/8).real*2*band*math.sin(k1[2])/e1
            differences.extend([
                abs(signal-predicted),
                abs(np.trace(delta@ax[2]@taste_p)-signal/2),
                abs(np.trace(delta@ax[2]@(eye-taste_p))-signal/2),
                abs(np.trace(delta@ax[2]@taste_p@gamma5)),
            ])
            assert sign*signal >= ideal-1e-12
            plusminus.append(signal)
        rows.append({"chord_xyz_over_m":coords, "current_for_plus_minus_kick":plusminus})
    pulse = data["example_weak_pulse"]
    n = main["sites_per_axis"]
    copies = len(old["relative_masses"])*n**3
    m2 = sorted(old["relative_masses"])[1]*mass
    first_nonzero = 2*math.hypot(mass, 2*band*math.sin(math.pi/n))
    detuning = min(first_nonzero,2*m2)-2*mass
    theta = pulse["dimensionless_drive_area_bound"]
    order = pulse["number_of_convolved_equal_time_rectangles"]
    tau = pulse["individual_rectangle_width_in_hbar_over_m"]
    # Bound the interaction-picture propagator after the first Dyson term.
    rem = theta**2*math.exp(theta)/2
    min_amp = theta/2*(1-(1/(2*tau))**order)-rem
    max_amp = theta*min(1,2/(tau*detuning/mass))**order+rem
    outside = copies*(max_amp/min_amp)**2
    nwait = pulse["number_independent_pre_kick_waits"]
    twait = pulse["each_wait_uniform_width_in_hbar_over_m"]
    # Each time average at the minimum interband frequency gives <= 1/twait.
    residual_initial = 8*copies*theta*math.exp(theta)*(1/twait)**nwait/(4*min_amp**2)
    assert finite > 0.6 and 0<outside<eps and max(differences)<1e-12
    return {
        "worst_initial_chord_over_m":r, "overlap_lower":cmin, "postkick_velocity_lower":vmin,
        "good_pair_signed_current_lower":ideal, "finite_window_current_error":read_error,
        "two_percent_contaminated_total_signed_current_lower":finite,
        "monotone_ramp_current_error_max":ramp_error,
        "finite_ramp_and_wait_current_lower":finite-ramp_error,
        "plus_minus_kick_current_separation_lower":2*(finite-ramp_error),
        "light_Q_taste_signed_current_lower_for_finite_ramp":q_taste_lower,
        "sample_rows":rows, "checked_matrix_identity_absolute_tolerance":1e-12,
        "first_nonzero_momentum_pair_gap_MeV":first_nonzero, "off_resonant_detuning_lower_MeV":detuning,
        "mass_momentum_blocks_upper":copies, "off_resonant_pair_fraction_upper":outside,
        "four_channel_expected_target_pairs_lower_per_weak_pulse":4*min_amp**2,
        "four_channel_expected_target_pairs_upper_per_weak_pulse":4*(theta/2*(1+(1/(2*tau))**order)+rem)**2,
        "initial_coherence_current_error_after_random_wait":residual_initial,
        "preparation_duration_s":order*tau*hb/mass,
        "maximum_random_delay_s":nwait*twait*hb/mass,
        "maximum_kick_time_s":pack["monotone_kick_duration_in_hbar_over_m"]*hb/mass,
        "read_window_s":pack["uniform_read_window_in_hbar_over_m"]*hb/mass,
    }


def quant(v):
    if isinstance(v,dict):
        return {k:quant(x) for k,x in v.items()}
    if isinstance(v,list):
        return [quant(x) for x in v]
    if isinstance(v,(np.floating,float)):
        return float(format(v,".10g"))
    return v


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    values = quant(calc(load("independent_inputs.json")))
    target = HERE/"independent_results.json"
    if args.check:
        if values != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3825 independent results differ")
        print("3825 independent check passed")
    else:
        target.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")
