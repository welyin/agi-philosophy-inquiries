"""Independent circular-phase and route test from the two publications' text."""
import argparse
import cmath
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAU = 2 * math.pi


def wrap(phase):
    return cmath.phase(cmath.exp(1j * phase))


def calculate():
    # Independent transcription of Akhtar Fig. 4a and Blakestad Table I.
    y1, y50 = 1.8690, 3.7988
    observed = cmath.exp(1j * y50)
    expected = cmath.exp(1j * y1)**50
    residual = cmath.phase(observed * expected.conjugate())
    radius = abs(residual)
    coeffs = (49, -50, 1)
    vertex_coeff = max(sum(a*b for a,b in zip(coeffs, branch))
                       for branch in itertools.product((-1, 1), repeat=3))
    angles = [(y50-y1+TAU*j)/49 for j in range(49)]
    def predictions(r):
        return sorted(((r-1)*a+y1) % TAU for a in angles)
    # Which extra holdouts can actually separate all common-trigger candidates?
    counts = {str(r): (49 // math.gcd(r-1,49)) for r in (2,8,15,50)}
    for r, n in counts.items():
        measured = {round(a,9) for a in predictions(int(r))}
        assert len(measured) == n
    points = predictions(2)
    gaps = [b-a for a,b in zip(points,points[1:])] + [TAU-points[-1]+points[0]]
    # Distinct measured two-ion recooling heat intervals at five quoted halfwidths.
    horizontal = [16.6 - 5*1.8,16.6 + 5*1.8]
    turning = [53.0 - 5*1.2,53.0 + 5*1.2]
    return {"phase_residual": residual, "complex_plane_chord": abs(observed-expected),
            "per_raw_fringe_tight": radius/vertex_coeff, "conditional_relative_bound": radius/51,
            "extra_roundtrips_to_distinct_common_trigger_predictions": counts,
            "four_link_half_spacing_rad": min(gaps)/2,
            "disjoint_two_ion_intervals_five_widths": [horizontal, turning],
            "minimum_two_ion_difference_quanta": turning[0]-horizontal[1]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    output = calculate()
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    assert cfg["akhtar"]["static_referenced_offsets_rad"] == [1.869, 3.7988]
    assert cfg["blakestad"]["horizontal_vertical_recooling_quanta_two_ions"] == [[16.6,1.8],[53.0,1.2]]
    src = json.loads((HERE/"results.json").read_bytes())
    for value, key in [(output["phase_residual"], "signed_circular_residual"),
                       (output["per_raw_fringe_tight"], "equal_bound_per_raw_fringe_sharp")]:
        assert math.isclose(value, src["phase"][key], abs_tol=2e-11)
    path = HERE/"independent_results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
    else:
        saved = json.loads(path.read_bytes())
        for key in output:
            if isinstance(output[key],float):
                assert math.isclose(output[key],saved[key],abs_tol=1e-12)
            else:
                assert output[key] == saved[key]
        print("2934 independent source transcription, circular aliases and heat intervals verified.")
