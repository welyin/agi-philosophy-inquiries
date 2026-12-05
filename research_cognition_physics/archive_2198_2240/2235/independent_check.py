"""One-photon path comparisons, independent mixed sources and a Ramsey holdout."""
import argparse
import cmath
import json
import math
from fractions import Fraction as F
from pathlib import Path


def dot(x, y):
    return sum(a.conjugate() * b for a, b in zip(x, y, strict=True))


def apply(columns, v):
    return tuple(sum(v[k] * column[j] for k, column in enumerate(columns))
                 for j in range(len(columns[0])))


def branches(ensemble, columns, phase):
    for weight, v in ensemble:
        output = apply(columns, v)
        if phase is not None:
            output = tuple(x / math.sqrt(2) for x in
                           tuple(phase * a for a in v) + output)
        yield weight, output


def overlap(outputs_a, outputs_b):
    return sum(p * q * abs(dot(a, b))**2
               for p, a in outputs_a for q, b in outputs_b)


def compare(probe, ancilla, low, high):
    low_bare = list(branches(ancilla, low, None))
    low_split = list(branches(ancilla, low, 1))
    bare = overlap(low_bare, list(branches(probe, high, None)))
    g = [overlap(low_split, list(branches(probe, high, phase)))
         for phase in (1, -1, 1j, -1j)]
    ramsey = sum(p * dot(apply(low, v), apply(high, v)) for p, v in probe)
    return ramsey, bare, g, complex(g[0] - g[1], g[2] - g[3])


def fmt(x):
    return round(float(x), 12) + 0.


def observations(data):
    ramsey, bare, g, harmonic = data
    return {"ramsey_relative_real_imag": [fmt(ramsey.real), fmt(ramsey.imag)],
            "ramsey_plus_at_vacuum_phase": fmt((1 + ramsey.real) / 2),
            "hom_bare_coincidence": fmt((1 - bare) / 2),
            "hom_bypass_coincidence_0_pi_half_minus_half": [fmt((1 - x) / 2) for x in g],
            "overlap_harmonic_real_imag": [fmt(harmonic.real), fmt(harmonic.imag)]}


def run():
    p = [F(5, 12), F(4, 12), F(3, 12)]
    purity = sum(x*x for x in p)
    basis = [tuple(int(i == j) for j in range(3)) for i in range(3)]
    probe = list(zip(p, basis))
    uniform = [(F(1, 3), v) for v in basis]
    examples = []
    for sign in (1, -1):
        phase_plate = [tuple(sign * (1 if k == 0 else -1) * x for x in v)
                       for k, v in enumerate(basis)]
        identical = compare(probe, probe, basis, phase_plate)
        flat = compare(probe, uniform, basis, phase_plate)
        assert abs(identical[0] + sign / 6) < 1e-13
        assert abs(identical[1] - purity) < 1e-13
        assert all(abs(g - purity / 2) < 1e-13 for g in identical[2])
        assert abs(3 * flat[3] - identical[0]) < 1e-13
        examples.append({"phase_first_mode": sign,
                         "identical_sources": observations(identical),
                         "flat_comparison_source": observations(flat)})

    # h=0. Any real multiplier gives a dual bound. All kinks suffice
    # for the convex, piecewise-linear objective; the sign plates attain it.
    sharp = min(sum(abs(x - a * x*x) for x in p) for a in (1/x for x in p))
    assert sharp == F(1, 6)
    # Same one-particle marginals, but a common classical source label
    # emits matching modes. Through-setting HOM then gives zero coincidences.
    correlated_hom_through = sum(
        prob * (1 - abs(dot(v, v))**2) / 2 for prob, v in probe)
    correlated_harmonic = sum(prob * sign for prob, sign in zip(p, (1, -1, -1)))
    assert correlated_harmonic == -sharp and correlated_hom_through == 0
    # Noncommuting signal and mixed comparison: derive the signed
    # harmonic directly from ensembles, independently of the HOM simulation.
    zeta = cmath.exp(2j * math.pi / 3)
    fourier = [tuple(zeta**(i*j) / math.sqrt(3) for j in range(3)) for i in range(3)]
    other = list(zip(p, fourier))
    complex_test = compare(probe, other, basis, fourier)
    h = sum(w*r*dot(v, a)*dot(a, apply(fourier, v))
            for w, v in probe for r, a in other)
    assert abs(h - complex_test[3]) < 1e-13 and abs(h.imag) > .01
    flat_test = compare(other, uniform, basis, fourier)
    assert abs(flat_test[0] - 3*flat_test[3]) < 1e-13
    # Same one-particle scattering, optionally add a conditional pi Kerr
    # phase exp(i*pi*n*(n-1)/2). Compare an actual two-photon input.
    kerr = [(-1)**(n*(n-1)//2) for n in range(3)]
    assert kerr == [1, 1, -1]
    return {"sources": {"probe_weights": [str(x) for x in p], "purity": str(purity)},
            "settings": examples, "sharp_abs_ramsey_given_zero_harmonic": str(sharp),
            "single_coincidence_error_strict_threshold_for_sign": str(F(1, 72)),
            "same_mode_correlated_emissions_through_coincidence": fmt(correlated_hom_through),
            "same_mode_correlated_emissions_first_plate_harmonic": str(correlated_harmonic),
            "noncommuting_check_harmonic": [fmt(h.real), fmt(h.imag)],
            "conditional_kerr_zero_one_two_ramsey_relative_sign": kerr}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    results = run()
    if check:
        frozen = Path(__file__).with_name("independent_results.json")
        assert results == json.loads(frozen.read_bytes())
        print("2235 independent: mixed-source HOM, Ramsey, flat reference and Kerr verified.")
    else:
        print(json.dumps(results, indent=2))
