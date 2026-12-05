"""Late-only GW250114 ringdown bounds conditional on the prograde 220 Kerr fit."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def fit_frequency(spin):
    return 1.5251 - 1.1568*(1-spin)**.1292


def fit_quality(spin):
    return .7 + 1.4187*(1-spin)**(-.4990)


def spin_for_quality(quality):
    return 1-((quality-.7)/1.4187)**(-1/.4990)


def read_horizon(spin, mass_time_s):
    root = math.sqrt(1-spin*spin)
    omega = spin / (2*mass_time_s*(1+root))
    kappa = root / (2*mass_time_s*(1+root))
    irr = mass_time_s*math.sqrt((1+root)/2)
    u = (2*irr*omega)**2
    kappa_from_area = (1-2*u)/(4*irr*math.sqrt(1-u))
    assert 0 <= u <= .5 and math.isclose(kappa, kappa_from_area, rel_tol=1e-12)
    return irr, omega, kappa


def run():
    fmin, fmid, fmax = 241., 247., 253.
    gmin, gmid, gmax = 189., 221., 260.
    quality = math.pi*fmid/gmid
    spin = spin_for_quality(quality)
    mass = fit_frequency(spin)/(2*math.pi*fmid)
    irr, omega, kappa = read_horizon(spin, mass)
    # Conservative multiplicative factors containing either fit-error convention
    # whenever the registered relative-error envelopes against the reference hold.
    q_factor = 1/(1-.0088)
    freq_factor = 1/(1-.0185)
    q_lo, q_hi = math.pi*fmin/gmax, math.pi*fmax/gmin
    spin_lo = spin_for_quality(q_lo/q_factor)
    spin_hi = spin_for_quality(q_hi*q_factor)
    mass_lo = fit_frequency(spin_lo)/(freq_factor*2*math.pi*fmax)
    mass_hi = fit_frequency(spin_hi)*freq_factor/(2*math.pi*fmin)
    irr_lo, _, _ = read_horizon(spin_hi, mass_lo)
    irr_hi, _, _ = read_horizon(spin_lo, mass_hi)
    def ratio(j):
        return 2*j/math.sqrt(1-j*j)
    ratio_lo, ratio_hi = ratio(spin_lo), ratio(spin_hi)
    # The four corners use the inferred spin and mass as a surrounding box.
    _, omega_lo, _ = read_horizon(spin_lo, mass_hi)
    _, omega_hi, _ = read_horizon(spin_hi, mass_lo)
    _, _, kappa_lo = read_horizon(spin_hi, mass_hi)
    _, _, kappa_hi = read_horizon(spin_lo, mass_lo)
    for i in range(21):
        f = fmin+(fmax-fmin)*i/20
        for j in range(21):
            damping = gmin+(gmax-gmin)*j/20
            for qscale in (1/q_factor, q_factor):
                jtrial = spin_for_quality(math.pi*f/damping*qscale)
                assert spin_lo-1e-12 <= jtrial <= spin_hi+1e-12
                for fscale in (1/freq_factor, freq_factor):
                    trial_mass = fit_frequency(jtrial)*fscale/(2*math.pi*f)
                    irr_x, omega_x, kappa_x = read_horizon(jtrial, trial_mass)
                    assert irr_lo-1e-12 <= irr_x <= irr_hi+1e-12
                    assert omega_lo-1e-10 <= omega_x <= omega_hi+1e-10
                    assert kappa_lo-1e-10 <= kappa_x <= kappa_hi+1e-10
    def rnd(value):
        if isinstance(value,(list,tuple)):
            return [rnd(x) for x in value]
        return round(value, 9)
    result = {
        "round": 2467, "frame": "detector, times in SI",
        "LVK_late_220_f_Hz": [fmin, fmid, fmax],
        "LVK_late_220_amplitude_decay_per_second": [gmin, gmid, gmax],
        "Berti_table_VIII_prograde_j_interval": [0,.99],
        "fit_reported_max_percent_F_Q": [1.85,.88],
        "representative_plug_in_not_posterior_median": {
            "Q": rnd(quality), "spin": rnd(spin), "mass_ms": rnd(1000*mass),
            "irreducible_mass_ms": rnd(1000*irr),
            "quadrupole_horizon_frequency_Hz": rnd(omega/math.pi),
            "kappa_per_second": rnd(kappa), "twice_Omega_over_kappa": rnd(ratio(spin))
        },
        "outer_envelope_rounded_at_9_decimals": {
            "Q": rnd((q_lo,q_hi)), "spin": rnd((spin_lo,spin_hi)),
            "irreducible_mass_ms": rnd((1000*irr_lo,1000*irr_hi)),
            "quadrupole_horizon_frequency_Hz": rnd((omega_lo/math.pi,omega_hi/math.pi)),
            "kappa_per_second": rnd((kappa_lo,kappa_hi)),
            "twice_Omega_over_kappa": rnd((ratio_lo,ratio_hi)),
            "cyclic_quadrupole_frequency_over_amplitude_decay": rnd((ratio_lo/(2*math.pi),ratio_hi/(2*math.pi))),
            "two_LVK_marginals_nominal_union_lower_probability": .8
        },
        "relative_to_peak_ms_rounded_references": {
            "LVK_initial_end": -40*.354, "late_220_start": 10.5*.337,
            "Lu_direct_start": -7*.337, "Lu_direct_end": -7*.337+200,
            "duration_of_Lu_window_after_LVK_late_start_ms": 200-17.5*.337
        }
    }
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    raw = (json.dumps(result,indent=2)+"\n").encode()
    out = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert json.loads(out.read_text(encoding="utf-8")) == result
    else:
        out.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
