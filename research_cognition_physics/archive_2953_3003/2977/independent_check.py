"""Cross-check the disjoint-tap bound, a bypass countermodel and the off-dark signed exchange."""
import argparse
import cmath
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def transfer(phase, left, right):
    # Reciprocal waveguide amplitudes for ordered point sources, per-tap gamma factored out.
    return sum(wa*wb*cmath.exp(1j*phase*abs(a-b)) for a,wa in left for b,wb in right)


def solve():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    data = cfg["calibration_two_tap"]
    gamma = data["individual_tap_gamma_over_2pi_MHz"]
    relaxation = [1/t for t in data["T1_chip_A_us"]]
    indirect_cap = math.sqrt(math.prod(relaxation))/(4*math.pi)
    observed = cfg["two_tap_holdout"]["abs_g_over_2pi_MHz"]
    # Intrinsic loss and extra uncorrelated loss only make this upper bound looser.
    # Verify factorization including unequal signed taps over a continuum sample.
    left = [(0,0.8),(1.03,-0.66),(1.11,0.52)]
    right = [(2.72,-1.2),(3.70,0.68)]
    worst = 0.
    for j in range(401):
        phase = math.pi*j/137
        joint = abs(transfer(phase,left,right))**2
        separate = transfer(phase,left,left).real * transfer(phase,right,right).real
        worst = max(worst,abs(joint-separate))
    assert worst < 1e-12
    # An independent direct, reciprocal constant exchange J0 fits the one dark point.
    # Track signed exchange over detuning to expose the residual distinction.
    a,b,c = ([(x,1.) for x in v] for v in
             (data["tap_coordinates_A"],data["tap_coordinates_B_braided"],cfg["countermodel_B_tap_coordinates"]))
    ratios = [1.0,0.85,1.15]
    rows = []
    for ratio in ratios:
        phase = math.pi*ratio/2
        scale = gamma*ratio/2  # capacitive ohmic law in this proposed comparison
        rows.append(dict(frequency_ratio=ratio,
            interleaved_g_MHz=scale*transfer(phase,a,b).imag,
            separated_plus_constant_g_MHz=observed+scale*transfer(phase,a,c).imag))
    assert abs(rows[0]["interleaved_g_MHz"]-observed)<1e-10
    assert abs(rows[0]["separated_plus_constant_g_MHz"]-observed)<1e-10
    return dict(separated_bound_MHz=indirect_cap, required_bypass_min_MHz=observed-indirect_cap,
                central_ratio=observed/indirect_cap, illustrative_distinct_spectra=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--write",action="store_true")
    opts.add_argument("--check",action="store_true")
    args = parser.parse_args()
    values = solve()
    path = HERE/"independent_results.json"
    if args.write:
        with path.open("x",encoding="utf8") as f:
            json.dump(values,f,indent=2)
            f.write("\n")
    else:
        ref = json.loads(path.read_bytes())
        for k in ("separated_bound_MHz","required_bypass_min_MHz","central_ratio"):
            assert math.isclose(ref[k],values[k],rel_tol=1e-11)
        for row,old in zip(values["illustrative_distinct_spectra"],ref["illustrative_distinct_spectra"],strict=True):
            assert row.keys() == old.keys()
            assert all(abs(row[k]-old[k])<1e-10 for k in row)
        print("2977 cross-tap interference, lifetime bound and competing direct coupling verified.")
