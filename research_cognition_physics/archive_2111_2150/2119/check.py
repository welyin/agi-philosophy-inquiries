"""Charged, spherical exterior with a paid charge deposit and later neutral clocks."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def horizon(mass, charge):
    assert np.all(mass > np.abs(charge))
    return mass + np.sqrt(mass**2 - charge**2)


def neutral_readings(mass, charge, radii):
    # R^4 times the orbital frequency squared. Check it independently from f'(R).
    u = []
    for radius in radii:
        f = 1 - 2*mass/radius + charge**2/radius**2
        fp = 2*mass/radius**2 - 2*charge**2/radius**3
        fpp = -4*mass/radius**3 + 6*charge**2/radius**4
        # Timelike circular orbit and positive second derivative of effective potential.
        ell2 = radius**3*fp/(2*f-radius*fp)
        assert ell2 > 0 and fpp*(1+ell2/radius**2)-4*fp*ell2/radius**3+6*f*ell2/radius**4 > 0
        u.append(radius**4*fp/(2*radius))
    return np.array(u)


def infer_charge_square(radii, observations):
    r1, r2 = radii
    return (r1*observations[1]-r2*observations[0])/(r2-r1)


def charge_from_two_epochs(before, after, radii, delivered):
    return (infer_charge_square(radii, after) - infer_charge_square(radii, before) - delivered**2)/(2*delivered)


def compare(inp, sign):
    mass, deposit = inp["mass"], inp["delivered_mass"]
    charge = sign*inp["charge_magnitude"]
    delivered = inp["delivered_charge"]
    initial = float(horizon(mass, charge))
    final = float(horizon(mass+deposit, charge+delivered))
    nodes, weights = np.polynomial.legendre.leggauss(24)
    t = (1+nodes)/2
    m, q = mass + deposit*t, charge + delivered*t
    r = horizon(m, q)
    dr = deposit + (m*deposit-q*delivered)/np.sqrt(m*m-q*q)
    kappa = (r-m)/(r*r)
    phi = q/r
    geom = float((weights/2) @ (kappa*r*dr))
    electric = float((weights/2) @ (phi*delivered))
    assert abs(geom+electric-deposit) < 1e-10
    mmax = max(abs(charge), abs(charge+delivered))
    lower_r = mass+math.sqrt(mass**2-mmax**2)
    positive_flux_bound = deposit - mmax*abs(delivered)/lower_r
    assert positive_flux_bound > 0
    radii = inp["areal_radii"]
    before = neutral_readings(mass, charge, radii)
    after = neutral_readings(mass+deposit, charge+delivered, radii)
    tolerance = inp["orbital_R4Omega2_absolute_tolerance"]
    recovered = []
    for errors in itertools.product((-tolerance, tolerance), repeat=4):
        recovered.append(charge_from_two_epochs(before+errors[:2], after+errors[2:], radii, delivered))
    other_mass = inp["unequal_mass_deposit_holdout"][0 if sign == 1 else 1]
    other = neutral_readings(mass+other_mass, charge+delivered, radii)
    recovered_other = charge_from_two_epochs(before, other, radii, delivered)
    assert abs(recovered_other-charge) < 1e-10
    assert all(x*sign > 0 for x in recovered)
    assert np.allclose(neutral_readings(mass+deposit, -charge-delivered, radii), after)
    return dict(initial_signed_charge=charge, initial_r_plus=round(initial,9),
        final_r_plus=round(final,9), delta_area_over_4pi=round(final**2-initial**2,9),
        integrated_electric_work=round(electric,9), integrated_area_term=round(geom,9),
        exterior_null_flux_lower_bound_per_unit_profile=round(positive_flux_bound,8),
        neutral_R4Omega2_before=[round(x,8) for x in before],
        neutral_R4Omega2_after=[round(x,8) for x in after],
        inferred_initial_charge_interval=[round(min(recovered),8), round(max(recovered),8)],
        blind_mass_deposit=other_mass, inferred_charge_blind_mass=round(recovered_other,8))


def run():
    setup = json.loads((HERE/"inputs.json").read_bytes())
    opposite = [compare(setup, sign) for sign in (1,-1)]
    assert opposite[0]["neutral_R4Omega2_before"] == opposite[1]["neutral_R4Omega2_before"]
    diff = np.subtract(opposite[1]["neutral_R4Omega2_after"], opposite[0]["neutral_R4Omega2_after"])
    assert np.allclose(diff,4*setup["charge_magnitude"]*setup["delivered_charge"])
    return {"cases":opposite,"heldout_neutral_difference_at_both_radii":diff.tolist()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    dest = HERE/"results.json"
    raw = (json.dumps(run(), indent=2)+"\n").encode()
    if cli.parse_args().check:
        if dest.read_bytes() != raw:
            raise ValueError("Charge readout or horizon result changed")
    else:
        dest.write_bytes(raw)
    print("2119 signed charge, area work and two neutral clocks",hashlib.sha256(raw).hexdigest()[:12])
