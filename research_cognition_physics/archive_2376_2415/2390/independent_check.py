"""KEK-E246 table I, two disjoint photon tags, and a phase-blindness check."""
import argparse
import hashlib
import json
from fractions import Fraction
from math import hypot, sqrt
from pathlib import Path

# Rows are 2 gamma then 1 gamma, with three disjoint event-selection classes
# in each. Columns are periods I, II, III. The printed digits use 1e-5.
DATA = [
    [(112, 667), (-317, 729), (-596, 711)],
    [(-735, 1022), (1225, 858), (-37, 754)],
    [(-385, 899), (640, 1268), (-473, 1201)],
    [(-1393, 956), (-1366, 1042), (1113, 1035)],
    [(1014, 1069), (-1114, 1280), (-1088, 1022)],
    [(228, 1134), (-1660, 1531), (951, 1195)],
]


def weighted_mean(points):
    weights = [1 / err**2 for val, err in points]
    return (sum(w * val for w, (val, err) in zip(weights, points)) / sum(weights),
            sqrt(1 / sum(weights)))


def spin_readout(t, cosine, m_lepton, xi):
    # One real helicity convention, in MeV. Overall real factors divide out.
    m_kaon, m_pion = 493.677, 134.977
    delta = m_kaon**2 - m_pion**2
    triangle = ((m_kaon + m_pion)**2 - t) * ((m_kaon - m_pion)**2 - t)
    long = sqrt(triangle / t)
    timelike = (delta + t * xi) / sqrt(t)
    amplitude_1 = sqrt(1 - cosine**2) * long
    amplitude_2 = m_lepton * (timelike - cosine * long) / sqrt(t)
    norm = abs(amplitude_1)**2 + abs(amplitude_2)**2
    return norm, 2 * (amplitude_1.conjugate() * amplitude_2).imag / norm


def solve():
    groups = [[(1e-5 * val, 1e-5 * err)
               for row in DATA[start:start + 3] for val, err in row]
              for start in (0, 3)]
    phi_2, phi_1 = .327, .287
    (p2, s2), (p1, s1) = [weighted_mean(group) for group in groups]
    expect = p2 * phi_1 / phi_2
    residual = p1 - expect
    residual_se = hypot(s1, s2 * phi_1 / phi_2)
    raw = groups[0] + groups[1]
    common_pt, common_pt_se = weighted_mean(raw)
    chi = sum(((y - common_pt) / se)**2 for y, se in raw)
    xi, xi_se = weighted_mean([(p2 / phi_2, s2 / phi_2), (p1 / phi_1, s1 / phi_1)])
    diff = phi_2 - phi_1
    xi_with_b = (p2 - p1) / diff
    b = p2 - phi_2 * xi_with_b
    se_with_b = hypot(s2, s1) / diff
    b_se = hypot(phi_1 * s2, phi_2 * s1) / diff
    # Rounding the printed table alone gives .00223434; the paper quotes .0023.
    assert abs(common_pt + .0017) < .00005 and abs(common_pt_se - .00223434) < .00000001
    assert abs(chi / 17 - .78) < .015
    assert abs(xi + .0053) < .0001 and abs(xi_se - .0071) < .0001

    grid_points = 0
    for mass in [105.658, .510999]:
        for frac in [.01, .2, .5, .8, .99]:
            t = mass**2 + frac * ((493.677 - 134.977)**2 - mass**2)
            for cosine in [-.91, -.3, 0., .47, .93]:
                direct = spin_readout(t, cosine, mass, -.1+.01j)
                mirror = spin_readout(t, cosine, mass, -.1-.01j)
                assert direct[0] == mirror[0] and direct[1] == -mirror[1] and direct[1] > 0.
                grid_points += 1
    _, signed = spin_readout(60000., .3, 105.658, -.1+.01j)
    # An example pair of acceptance weights; only their integrals, not shapes,
    # are taken from E246. Third shape is a proposed distinguishing moment.
    def integral_power(degree):
        return sum(Fraction(a, i + degree + 1) for i, a in enumerate([1, -6, 6]))
    assert integral_power(0) == integral_power(1) == 0
    third = 3 * integral_power(2)
    assert third == Fraction(1, 10)
    def numbers(**fields):
        return {key: round(value, 9) for key, value in fields.items()}

    return {
        "source": "KEK E246, Phys. Rev. Lett. 93 131601, Table I and equations (1),(2).",
        "published_2gamma_1gamma_good_counts_million": [6.3, 5.5],
        "tag_2gamma": numbers(mean=p2, stat_se=s2, phi=phi_2),
        "tag_1gamma": numbers(mean=p1, stat_se=s1, phi=phi_1),
        "heldout_1gamma": numbers(predicted_from_2gamma=expect, observed=p1,
                                   difference=residual, stat_se=residual_se, stat_z=residual/residual_se),
        "cross_checks": numbers(common_pt=common_pt, common_pt_stat_se=common_pt_se,
                                chi2_17=chi, common_xi=xi, common_xi_stat_se=xi_se),
        "with_free_common_offset": numbers(xi=xi_with_b, stat_se=se_with_b, bias=b, bias_stat_se=b_se,
                                           se_ratio=se_with_b/xi_se),
        "conjugate_pair": {"born_grid_points": grid_points,
                           "example_signed_y_raw_helicity_convention": [round(signed, 9), round(-signed, 9)],
                           "muon_2gamma_template_pair": [phi_2*.01, -phi_2*.01],
                           "muon_1gamma_template_pair": [phi_1*.01, -phi_1*.01]},
        "signed_moment_null": {"first_two": [0,0], "third_illustrative": str(third)},
        "limits": "Stat-only tag comparison uses distinct events and fixed published transfer factors; calibration uncertainties are shared."
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(solve(), ensure_ascii=False, indent=2) + "\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert raw == target.read_bytes()
    else:
        with target.open("xb") as handle:
            handle.write(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
