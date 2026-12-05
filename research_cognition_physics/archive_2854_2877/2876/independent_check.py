"""Independent proper-energy match and finite-packet to double-tag checks."""
import argparse
import json
import math
from decimal import Decimal as D, getcontext
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
getcontext().prec = 80


def prior(n, name="inputs"):
    source, = HERE.parents[1].glob(f"archive_*/{n}/{name}.json")
    return json.loads(source.read_text("utf8"))


def threshold():
    particle = prior(2852)
    pq = D(str(particle["momentum_abs_GeV"]))
    up, down = [D(str(particle["masses_GeV"][f])) for f in ("u", "d")]
    mdiff = (pq*pq+down*down).sqrt()-(pq*pq+up*up).sqrt()
    pin = D(str(prior(2822)["central_momentum_eV"])) * D("1e-9")
    me = D(str(prior(2822)["electron_MeV"])) * D(".001")
    support = D("1e16")
    # Bracket the exact two-body energy balance, after the 9 MeV field payout.
    def residual(p):
        return (p*p + me*me).sqrt() + ((pin-p)**2+support**2).sqrt()-support+mdiff-pin
    lo, hi = pin - D(".001"), pin
    assert residual(lo) < 0 < residual(hi)
    for _ in range(185):
        mid=(lo+hi)/2
        if residual(mid) <= 0:
            lo=mid
        else:
            hi=mid
    selected=(lo+hi)/2
    freq_resid = residual(pin) * D("1e9")
    recoil = ((support*support+selected*selected).sqrt()-support) * D("1e9")
    return {"changed_quark_cost_eV": float(mdiff*D("1e9")), "unaltered_lepton_defect_eV":float(freq_resid),
            "required_longitudinal_shift_eV":float((pin-selected)*D("1e9")),
            "actual_source_recoil_eV":float(((support*support+(pin-selected)**2).sqrt()-support)*D("1e9")),
            "absorber_recoil_eV":float(recoil), "minimum_old_plusminus5eV_defect_eV": float(freq_resid-10),
            "positron_velocity_over_c":float(selected/(selected**2+me**2).sqrt())}


def discrete_receiver(speed):
    # Time-bin collision of P propagating fermion modes with a single empty dot.
    n, period, width = 256, 1024, 2e-10
    hbar_eVs = prior(2851)["hbar_GeV_s"]*1e9
    dt = width / n
    stay = math.exp(-10/n)
    take = math.sqrt(-math.expm1(-20/n))
    matched = np.zeros(period)
    matched[:n] = take * np.power(stay, np.arange(n)[::-1])
    norm = np.linalg.norm(matched)
    state = (matched/norm).astype(complex)
    packet = np.fft.fft(state, norm="ortho")
    assert abs(np.vdot(packet, packet)-1) < 2e-13
    # Simulate the complete ring and the separate stored mode; collect all rejected modes.
    stored = 0j
    for _ in range(n):
        incoming = state[0]
        state[0] = stay * incoming - take * stored
        stored = take * incoming + stay * stored
        state = np.roll(state,-1)
    prob = abs(stored)**2
    assert abs(prob + np.vdot(state,state) - 1) < 1e-13
    assert math.isclose(prob, -math.expm1(-20), rel_tol=6e-14)
    bandwidth = math.pi*hbar_eVs/(dt*.5)
    delta_p = 12
    mass_eV, reference_width = 1e25, 1e6
    cosine_shift = (12+6)*3*math.pi/(2*reference_width)
    # Bound the two energy defects over the full cosine support in all components.
    # Net kicks are almost longitudinal; retain transverse errors as well.
    kick_eV = 1.0001e9
    doppler = math.sqrt(3)*reference_width * kick_eV/mass_eV
    phase = doppler * width/hbar_eVs
    # Free radial dispersion nonlinearity over the entire longitudinal ring band.
    positron_mass_eV = prior(2822)["electron_MeV"]*1e6
    free_width = bandwidth*.5/speed
    longitudinal_remainder = positron_mass_eV**2 * free_width**2 / (2*(.999e9)**3)
    assert cosine_shift+2*phase < 2e-4 and bandwidth < 5 and bandwidth < delta_p
    return {"norm_into_dot":float(abs(stored)), "stored_probability":float(prob),
            "ring_remaining_norm2":float(np.vdot(state,state).real), "max_abs_delta_p_eV":bandwidth,
            "support_two_translation_error":cosine_shift, "support_doppler_per_pulse_phase":phase,
            "positive_root_longitudinal_dispersion_error_eV":longitudinal_remainder}


def tag_budget():
    cfg = prior(2867)
    mat = prior(2851)
    g = mat["g"]*cfg["slow_hop_ratio"]
    hbar = mat["hbar_GeV_s"]
    d0 = 18*mat["lambda"]-g*cfg["live_detuning_bound_over_g"]
    dark_pop = 4*g*g / (4*g*g+d0*d0)
    one = cfg["local_false_positive_given_out"] + dark_pop
    flags = prior(2853,"results")["one_way_all_trials_probability_interval"]
    herr = prior(2863)["preparation_instrument_half_diamond_error"]
    c = prior(2864,"results")["trial_weak_per_e"]
    tcap=2e-10
    edgepert = 2*g*tcap/hbar
    u = cfg["live_detuning_bound_over_g"]/2
    late = cfg["slow_sample_error_s"]*g/hbar
    angle = late + (math.pi/2+late)*u*u/2
    isolated_live = 1-2*(cfg["local_false_negative_given_in"]+
                            (math.sqrt(u*u+angle*angle)+math.sqrt(dark_pop))**2)
    # A downstream effect is propagated in the already selected TRUE outgoing sector.
    # Triangle inequality for amplitudes; finite sector probability includes all failures.
    qualified = (math.sqrt(-math.expm1(-20)*isolated_live)-edgepert-2e-4-.005-2*math.sqrt(2*dark_pop))**2
    true_product = c * .99**2 * qualified
    full_signal = flags[0]*true_product - 4*1.01**2*c*herr
    noise_per_flag = one**2+1e-51
    tests = {}
    for desc,signal,bg,count in (("ready",true_product,noise_per_flag,4e46),
                                ("starts",full_signal,(herr+flags[1])*noise_per_flag,3e54)):
        false_negative = math.exp(-count*signal)
        false_positive = min(1,count*bg)
        assert false_negative + false_positive < .01
        tests[desc]={"success_lower":signal, "bypass_upper":bg,"classification_error_upper":false_negative+false_positive}
    return {"two_empty_per_correct_ready":one**2,"two_empty_per_flagged_colour_start":(flags[1]+herr)*one**2,
            "slow_probe_disturbance_amplitude":edgepert, "isolated_double_efficiency_floor":isolated_live,
            "qualified_true_tag_lower":qualified, "separate_denominators":tests}


def close(a, b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    return math.isclose(a,b,rel_tol=3e-10,abs_tol=0)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    match=threshold()
    result={"threshold":match,"actual_ring":discrete_receiver(match["positron_velocity_over_c"]),
            "record":tag_budget()}
    path=HERE/"independent_results.json"
    if args.check:
        assert close(result,json.loads(path.read_text("utf8")))
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("2876 independent recoil, finite transfer and distinct floors PASS")
