"""Tagged Ge recoil and two readouts. Simon et al., table 3 and sections 5.3–5.5."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path


# angle: (assigned recoil keV, width/error, ionization fraction, statistical s.d.).
# Row order: elastic, the unresolved 563/596 keV gate, and the 835 keV gate.
TABLE = {
    120: [(94, 3, .347, .008), (80, 2, .328, .009), (76, 2, .301, .040)],
    165: [(123, 4, .337, .007), (104, 3, .314, .012), (100, 3, .314, .014)],
}


def bounds(function, intervals):
    values = [function(*point) for point in itertools.product(*intervals)]
    return [min(values), max(values)]


def ratio_holdout(branch):
    ae, ax = TABLE[120][0], TABLE[120][branch]
    be, bx = TABLE[165][0], TABLE[165][branch]
    # Measured N in raw electron-equivalent keV; Q values printed after division
    # by assigned recoil. The two held-out samples use a common ring gain.
    def estimator(qa_e, qa_x, qb_e, qb_x, rb_e, rb_x):
        return (qa_e / qa_x) * (qb_x / qb_e) * (rb_x / rb_e)

    center = [ae[2], ax[2], be[2], bx[2], be[0], bx[0]]
    spread = [ae[3], ax[3], be[3], bx[3], be[1], bx[1]]
    intervals = [(v - s, v + s) for v, s in zip(center, spread)]
    measured = estimator(*center)
    kinematic_ratio = bx[0] / be[0]
    assert abs((measured / kinematic_ratio) - ae[2]*bx[2]/(ax[2]*be[2])) < 1e-13
    return {
        "ion_pulse_ratio_165_measured_reconstructed": bx[0]*bx[2]/(be[0]*be[2]),
        "ion_pulse_ratio_165_predicted_from_120_and_tag": kinematic_ratio*ax[2]/ae[2],
        "ion_pulse_ratio_165_equal_loss_competitor": ax[2]/ae[2],
        "inferred_165_recoil_ratio_if_yield_contrast_transfers": measured,
        "tagged_ratio_165": kinematic_ratio,
        "rectangle": bounds(estimator, intervals),
        "rectangle_at_nominal_recoil_scale": bounds(estimator, intervals[:4]+[(v,v) for v in center[4:]]),
    }


def heat_check():
    pair = 2.96  # V: mean pair energy in eV divided by elementary charge.
    a_limits = [6.24/pair, 6.26/pair]  # 5.5 analysis vs 5.3 setup
    def to_meter(primary, ion, a):
        return (primary + a*ion)/(1+a)

    def from_meter(h, ion, a):
        return (1+a)*h - a*ion

    # A calibrated Gaussian location standing in for a common-weight mean is a
    # condition of the conservative check; noisy fitted centers need not obey a cut.
    assert all(abs(from_meter(to_meter(.87,.333,a),.333,a)-.87) < 1e-12 for a in a_limits)
    return {
        "published_heat_meter_fraction_and_stat_error": [.50,.03],
        "published_primary_heat_and_stat_error": [.87,.10],
        "primary_from_rounded_meters_and_bias_span": [from_meter(.50,.333,a) for a in a_limits],
        "field_only_max_at_admitted_ion_fraction_0p45": max(to_meter(0,.45,a) for a in a_limits),
        "primary_lower_at_heat_0p47_and_ion_at_most_0p45": min(from_meter(.47,.45,a) for a in a_limits),
        "unit_primary_allowed_heat_meter": bounds(to_meter, [(1,1),(.2,.45),a_limits]),
        "unit_primary_at_assumed_same_ion_mean_0p333": sorted(to_meter(1,.333,a) for a in a_limits),
    }


def run():
    first, second = ratio_holdout(1), ratio_holdout(2)
    assert first["rectangle"][1] < 1 < second["rectangle"][1]
    assert first["rectangle"][0] < first["tagged_ratio_165"] < first["rectangle"][1]
    assert second["rectangle"][0] < second["tagged_ratio_165"] < second["rectangle"][1]
    return {
        "round": 2244, "source": "Simon et al., NIM A 507 (2003) 643-656, table 3 and section 5",
        "ring_rows_recoil_keV_error_Q_stat": TABLE,
        "time_windows_ns": [[70,80],[80,87],[87,92]],
        "563_or_596_keV_gate": first, "835_keV_gate": second,
        "extra_relative_multiplier_to_reach_equal_loss_from_first_upper_corner": 1/first["rectangle"][1]-1,
        "same_Ge_heat": heat_check(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    target = Path(__file__).with_name("independent_results.json")
    encoded = (json.dumps(run(), indent=2)+"\n").encode()
    if parser.parse_args().check:
        if encoded != target.read_bytes():
            raise SystemExit("2244 independent results differ")
    else:
        target.write_bytes(encoded)
    print("2244 independent verified", hashlib.sha256(encoded).hexdigest()[:12])
