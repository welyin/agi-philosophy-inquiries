"""Magnetic flux assembled from two inventories in a finite spherical annulus."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def norm_sq(values):
    return sum(x * x for x in values)


def minimal_traces(n):
    """Balance traceless Cartan eigenvalues in the prescribed central cosets."""
    color_remainder = n % 3
    h = Fraction(color_remainder, 3)
    color = [h - 1] * color_remainder + [h] * (3 - color_remainder)
    w = Fraction(n % 2, 2)
    return norm_sq(color), norm_sq([w, -w])


def check_lattices(config):
    for triality, parity, charge in config["matter_triality_weak_parity_hypercharge"].values():
        assert (2 * triality + 3 * parity + charge) % 6 == 0
    for n in range(-12, 13):
        frac = Fraction(n % 3, 3)
        sampled = []
        for i in range(-4, 5):
            for j in range(-4, 5):
                x, y = frac + i, frac + j
                sampled.append(norm_sq([x, y, -x-y]))
        t3, t2 = minimal_traces(n)
        assert min(sampled) == t3
        assert min(2 * (Fraction(n % 2, 2) + k)**2 for k in range(-6, 7)) == t2
    return [d for d in config["parent_center_orders"] if all(n % (6 // d) == 0 for n in (2, 3))]


def geometry(config, n, field_energy):
    radii = np.asarray(config["area_radii"], dtype=float)
    g = config["model_G"]
    cosm = config["model_Lambda"]
    mass = config["integration_mass_by_n"]

    def areal_gradient(mass_value, strength):
        return 1 - 2*g*mass_value/radii + math.pi*g*strength/radii**2 - cosm*radii**2/3

    f = areal_gradient(mass[str(n)], float(field_energy))
    blank = areal_gradient(mass["0"], 0)
    assert min(f) > 0 and min(blank) > 0
    subtracted = radii * (blank - f)
    differences = np.diff(subtracted) / -np.diff(1/radii)
    np.testing.assert_allclose(differences, math.pi*g*float(field_energy), atol=1e-13, rtol=0)
    return [round(x, 10) for x in differences.tolist()]


def assembled_cartan():
    # Entries are (hypercharge, weak diagonal, color diagonal), in sixths.
    source2 = np.array([2, 0, 0, -2, -2, 4])
    source3 = np.array([3, 3, -3, 0, 0, 0])
    flipped_weak = source3[[0, 2, 1, 3, 4, 5]]
    made = {1:source3-source2, 2:source2, 3:source3, 5:source3+source2,
            6:source3+flipped_weak}
    for n, fields in made.items():
        assert fields[0] == n and sum(fields[1:3]) == sum(fields[3:]) == 0
        assert np.all((fields[3:] - 2*n) % 6 == 0)
        assert np.all((fields[1:3] - 3*n) % 6 == 0)
        t3, t2 = minimal_traces(n)
        assert Fraction(int(fields[3:] @ fields[3:]),36) == t3
        assert Fraction(int(fields[1:3] @ fields[1:3]),36) == t2
    return {str(n): x.tolist() for n,x in made.items()}


def compute():
    config = json.loads((HERE/"inputs.json").read_bytes())
    allowed_orders = check_lattices(config)
    assert allowed_orders == [6]
    coeff = config["radial_field_metric"]
    y, w, c = [Fraction(coeff[k]) for k in ("kappa_Y", "kappa_2", "kappa_3")]
    sectors = {}
    field_values = {}
    for n in (1, 2, 3, 5, 6):
        color, weak = minimal_traces(n)
        strength = y * Fraction(n, 6)**2 + w * weak + c * color
        field_values[n] = strength
        count = config["cap_divisions"]
        assert count > 2*config["absolute_winding_bound_for_cap_readout"] >= 2*abs(n)
        cap = np.exp(-2j*np.pi*n*np.arange(count+1)/count)
        phase_step = np.angle(cap[1:] * cap[:-1].conjugate())
        winding = -sum(phase_step)/(2*np.pi)
        np.testing.assert_allclose(winding, n, atol=1e-12)
        sectors[str(n)] = dict(tr_H3_squared=str(color), tr_H2_squared=str(weak),
                               K=str(strength), cap_winding=round(winding),
                               heldout_shell_pairs=geometry(config, n, strength))
    for sign in (-1, 1):
        predicted = field_values[2] + field_values[3] + sign * field_values[6]/3
        assert field_values[3+sign*2] == predicted
    # Lift to nonminimal color roots in a source with the very same n=1.
    root_shifted_color = [Fraction(4,3), Fraction(-2,3), Fraction(-2,3)]
    assert sum(root_shifted_color) == 0 and norm_sq(root_shifted_color) == Fraction(8,3)
    extra = 2*c
    wrong_source = geometry(config, 1, field_values[1]+extra)
    packet = json.loads((HERE/config["old_signed_work_and_return"]).read_bytes())
    old = packet["models"]["ideal"]["tags"]
    raw = {s: Fraction(str(old[s]["per_two_ready_roots_correct_work_and_return"]))
           for s in ("plus","minus")}
    assert raw == {"plus": Fraction(9,1024), "minus": Fraction(9,4096)}
    ready_mean = sum(raw[s]*field_values[n] for s,n in (("plus",5),("minus",1))) / sum(raw.values())
    uncensored = (2*field_values[5] + field_values[1])/3
    assert ready_mean != uncensored
    return dict(compatible_center_orders=allowed_orders, assembled_fields_in_sixths=assembled_cartan(), sectors=sectors,
                different_color_core_at_same_winding={"extra_K":str(extra),"D":wrong_source},
                correct_work_and_both_returns={s:str(p) for s,p in raw.items()},
                mean_K_given_both_returns_and_correct_work=str(ready_mean),
                mean_K_given_qualified_input=str(uncensored),
                summed_control_D_error=round(7*config["per_calibrator_absolute_D_error"]/3,10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = json.dumps(compute(), indent=2, ensure_ascii=False) + "\n"
    result = HERE / "results.json"
    if args.check:
        if json.loads(result.read_bytes()) != json.loads(output):
            raise SystemExit("Saved magnetic source calculations differ")
    else:
        result.write_text(output, encoding="utf-8")
    print("2024", hashlib.sha256(output.encode()).hexdigest()[:12])
