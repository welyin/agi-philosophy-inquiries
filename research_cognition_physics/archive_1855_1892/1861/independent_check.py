"""Distinguish energy created from vacuum from differential energy in an occupied massive beam."""
import argparse
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def inferred_mass(energy_gain, impulse_gain, initial_speed):
    assert 0 < energy_gain < impulse_gain and initial_speed*impulse_gain < energy_gain
    return (impulse_gain**2-energy_gain**2)*math.sqrt(1-initial_speed**2)/(2*(energy_gain-initial_speed*impulse_gain))


def run():
    receiver = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1845/check.py"))
    mass, momentum = receiver["CFG"]["old_mass_and_abs_momentum"]
    receiver_mass = receiver["CFG"]["receiver_rest_mass"]
    work = json.loads((HERE.parent/"1859/results.json").read_bytes())["source"]
    delta = work["single_X_energy"]
    speed = momentum/math.hypot(mass, momentum)
    rows = {}
    axis = np.array([1.,0.,0.])
    for candidate in (mass, 3*mass):
        e0 = candidate/math.sqrt(1-speed**2)
        e1 = e0+delta/2
        p0, p1 = (math.sqrt(e**2-candidate**2) for e in (e0,e1))
        gain = p1-p0
        tensors, rest_masses = [], []
        for e,p in ((e0,p0),(e1,p1)):
            # This old gate requires the appropriate received invariant-mass shell.
            receiver["local_gate"](receiver_mass,e,p,[axis,-axis])
            tensors.append(sum(receiver["density_tensor"](np.r_[e,sign*p*axis]) for sign in (-1,1)))
            rest_masses.append(math.sqrt((receiver_mass+e)**2-p**2))
        stress = tensors[1]-tensors[0]
        ratio = stress[1,1]/delta
        np.testing.assert_allclose(stress[0], [delta,0,0,0], atol=1e-13)
        np.testing.assert_allclose(ratio,1+candidate**2/(e0*e1))
        np.testing.assert_allclose(inferred_mass(delta/2,gain,speed),candidate,rtol=2e-12)
        # Derivatives have fixed signs on the measured interval; include calibration errors.
        measured = [inferred_mass(delta/2+se*.00005,gain+sp*.00012,speed+sv*.0001)
                    for se,sp,sv in itertools.product([-1,1],repeat=3)]
        rows[str(candidate)] = {"momentum_difference_per_receiver":round(gain,10),
             "energy_gain_per_receiver":round(delta/2,10),"stress_difference_over_paid_energy":round(ratio,10),
             "mass_interval_from_differential_readings":[round(min(measured),7),round(max(measured),7)],
             "flight_time_per_unit_length_paid_and_unpaid":[round(e1/p1,10),round(e0/p0,10)],
             "receiver_rest_energy_increase_over_unpaid":round(rest_masses[1]-rest_masses[0],10),
             "spacelike_transfer_norm_squared":round((delta/2)**2-gain**2,10)}
    assert rows[str(mass)]["mass_interval_from_differential_readings"][1] < rows[str(3*mass)]["mass_interval_from_differential_readings"][0]
    # With n collinear co-moving particles, even the complete integrated tensors coincide.
    p = math.sqrt((3*mass/math.sqrt(1-speed**2)+delta/2)**2-(3*mass)**2)
    four = np.r_[math.hypot(3*mass,p),p*axis]
    np.testing.assert_allclose(receiver["density_tensor"](four), 3*receiver["density_tensor"](four/3))
    return {"delta":delta,"prior_payment_given_ready_pair":work["P_paid_X_per_four_four"],
            "unpaid_speed":round(speed,10),"matched_free_beams":rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    dest = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert result==json.loads(dest.read_bytes())
        print("1861 independent PASS")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
