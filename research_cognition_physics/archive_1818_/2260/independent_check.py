"""Closed charge transfer: what field-free clock comparisons can identify."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path


def potential(r, inner, outer, left, right):
    # -U/(G q), with the inner shell carrying q and the outer -q.
    return left/max(r,inner)-right/max(r,outer)


def run():
    a,b = F(1,10), F(1,5)
    r1,r2,r3 = F(1),F(2),F(3)
    left,right = F(3,2),F(1,2)
    def obs(x,y,L=left,R=right):
        return potential(x,a,b,L,R)-potential(y,a,b,L,R)
    y1,y2 = obs(0,r1),obs(r1,r2)
    diff = y2/(1/r1-1/r2)
    fitted = (y1+diff*(1/r1-1/b))/(1/a-1/b)
    assert (fitted,fitted-diff) == (left,right)
    assert obs(r2,r3) == y2/3
    assert obs(r1,r2,F(1),F(1)) == 0 and obs(0,r1,F(1),F(1)) == 5
    # Change both putative anomalous terms and the electron rest contribution
    # by the same amount. Every comparison is invariant.
    for r in (0,a,b,r1,r2,r3):
        for shift in (F(-2),F(3,7)):
            assert potential(r,a,b,left,right) == potential(r,a,b,
                    (left+shift)-(2+shift)+2,(right+shift)-(2+shift)+2)
    voltage = 1000.0
    c, G, eps0 = 299792458,6.67430e-11,8.85418782e-12
    elementary_charge, electron_mass = 1.602176634e-19,9.109384e-31
    q = 4*math.pi*eps0*voltage/float(1/a-1/b)
    s = 4*math.pi*G*eps0*(electron_mass/elementary_charge)*voltage/c**2
    assert math.isclose(s,G*electron_mass*(q/elementary_charge)*float(1/a-1/b)/c**2)
    return {"dimensionless_example_center_outside1":str(y1),
            "outside1_outside2":str(y2),"outside2_outside3_holdout":str(obs(r2,r3)),
            "recovered_effective_coefficients":list(map(str,(fitted,fitted-diff))),
            "shell_radii_m":[float(a),float(b)],"example_voltage_difference_V":voltage,
            "example_transferred_charge_C":q,"absolute_reference_electrons":q/elementary_charge,
            "clock_half_difference_for_one_electron_mass_per_elementary_charge":s,
            "capacitor_energy_at_either_sign_J":0.5*q*voltage,
            "stored_energy_odd_half_difference_J":0}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    file = Path(__file__).with_name("independent_results.json")
    blob = (json.dumps(run(),indent=2)+"\n").encode()
    if cli.parse_args().check:
        if json.loads(file.read_bytes()) != json.loads(blob):
            raise ValueError("Changed field-free source comparison")
    else:
        file.write_bytes(blob)
    print("2260 independent shield and clocks",hashlib.sha256(blob).hexdigest()[:12])
