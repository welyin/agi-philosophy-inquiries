"""One charge pair on a finite material ring and two finite spectral supplies."""
import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import json
from math import comb, log2
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent


def stats(numbers):
    weights = [F(1, 2**e) for e in numbers]
    z = sum(weights)
    return z, sum(e*w for e, w in zip(numbers, weights))/z


def shell_test(spectra, even_count, odd_count):
    shells = []
    for energies in spectra:
        multiplicities = Counter()
        for e in energies:
            for i in range(even_count+1):
                for j in range(odd_count+1):
                    multiplicities[e+2*i+j] += comb(even_count, i)*comb(odd_count, j)
        shells.append(multiplicities)

    def hit(start, end):
        initial = sum(F(m, 2**h) for h, m in start.items())
        return sum(F(m*end[h], 2**h*(m+end[h])) for h, m in start.items())/initial

    fwd = hit(*shells)
    rev = hit(*shells[::-1])
    ratio = stats(spectra[1])[0]/stats(spectra[0])[0]
    assert fwd == ratio*rev
    return {"near_to_far":round(float(fwd), 12), "far_to_near":round(float(rev), 12),
            "rate_ratio":str(fwd/rev) if rev else None}


def evaluate():
    roles = json.loads((ARCHIVE/"../archive_1893_1929/1915"/"inputs.json").read_text(encoding="utf8"))
    assert roles["additional_matter_dictionary"]["C"]["charge_per_y_sign"] == 1
    n_values = range(-2, 3)
    spectra = []
    for u in (0, 1):
        spectrum = []
        for n in n_values:
            field = (n+u, n+u, n, n)
            divergence = tuple(field[k]-field[k-1] for k in range(4))
            assert divergence == (u, 0, -u, 0)
            energy = F(sum(x*x for x in field), 2)
            assert energy.denominator == 1 and energy == 2*n*n+u*(2*n+1)
            spectrum.append(int(energy))
        spectra.append(spectrum)
    z0, u0 = stats(spectra[0])
    z1, u1 = stats(spectra[1])
    p = z1/(z0+z1)
    near_gate = F(1, 3)/z0
    far_gate = F(2, 3)*F(1, 2)/z1
    assert near_gate/far_gate == z1/z0
    # Physical gate, in half-K units. Source bit releases K. The intermediate
    # buffer keeps the temporary half rung and returns empty after the second hop.
    field_energy = (0, 1, 2)
    bit_energy = (2, 0, 0)
    buffer = (0, 1, 0)
    assert [sum(row) for row in zip(field_energy, bit_energy, buffer)] == [2, 2, 2]
    finite = {f"{even_count}_even_{odd_count}_odd":shell_test(spectra, even_count, odd_count)
              for even_count, odd_count in ((0, 1), (8, 0), (8, 1), (8, 2), (8, 3), (16, 1))}
    parity_mixed = {}
    for odd_count in (0, 1, 2, 3):
        a = F(1, 3)**odd_count
        c = 1-2*p
        w = [(1+a)/2, (1-a)/2]
        mixed = sum(w[r]*z1*w[1-r]/(z0*w[r]+z1*w[1-r]) for r in (0, 1))
        assert mixed == p*(1-a*a)/(1-c*c*a*a)
        parity_mixed[str(odd_count)] = round(float(mixed), 12)
    return {"geometry_energies_over_K":spectra, "partition_functions":[str(z0),str(z1)],
            "conditional_mean_energies_over_K":[str(u0),str(u1)],
            "delta_internal_over_K":round(float(u1-u0), 12),
            "delta_free_over_K":round(-log2(float(z1/z0)), 12),
            "equilibrium_far":str(p),
            "addressed_one_bit_gate":{"forward":str(near_gate), "reverse":str(far_gate),
                                      "rate_ratio":str(near_gate/far_gate)},
            "fixed_finite_energy_shells":finite,
            "canonical_within_each_conserved_parity_from_near":parity_mixed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    raw = json.dumps(evaluate(), indent=2, sort_keys=True) + "\n"
    path = HERE/"independent_results.json"
    if checking:
        if raw != path.read_text(encoding="utf8"):
            raise SystemExit("independent results mismatch")
    else:
        path.write_text(raw, encoding="utf8")
    print(hashlib.sha256(raw.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
