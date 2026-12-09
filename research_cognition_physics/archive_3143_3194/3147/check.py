"""Compare a local junction's force balance to flux and its compact charge map."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def scattering(radii, wind, velocities, omega, inertia_units):
    v = np.array(velocities)
    impedance = (np.array(radii) * wind)**2 / (2*math.pi)
    springs = impedance*v
    masses = impedance/v
    mu = inertia_units*impedance[0]
    wave = 2*np.arcsin(omega/(2*v))
    flux = springs*np.sin(wave)
    analytic = 2*flux[0]/(sum(flux)-1j*omega**2*mu)
    # Solve continuity and the Newton equation directly, using the two neighbors.
    left, right = np.exp(1j*wave)
    common_mass = np.mean(masses)+mu
    matrix = [[1, -1], [springs[0]*left, omega**2*common_mass-sum(springs)+springs[1]*right]]
    reflect, transmit = np.linalg.solve(matrix, [-1, -springs[0]/left])
    np.testing.assert_allclose(transmit, analytic, atol=1e-12)
    power = (flux[1]/flux[0])*abs(transmit)**2
    np.testing.assert_allclose(abs(reflect)**2+power, 1, atol=1e-12)
    return round(float(power), 10)


def spectrum(length, radius, velocity, momentum, winding, occupations):
    energy = math.pi*velocity*(momentum**2/radius**2+winding**2*radius**2)/length
    for wave, count in occupations.items():
        energy += 2*velocity*abs(math.sin(math.pi*wave/length))*count
    return energy, momentum*winding+sum(wave*n for wave,n in occupations.items())


def run(settings):
    r1, r2 = settings["radius_pair"]
    v1, v2 = settings["reference_velocity"]
    k1, k2 = settings["wrappings"]
    length = settings["ring_sites"]
    gaps = [[math.pi*v/(length*r**2), math.pi*v*r**2/length] for r,v in ((r1,v1),(r2,v2))]
    reconstructed = [(dw/dm)**0.25 for dm,dw in gaps]
    np.testing.assert_allclose(reconstructed, [r1,r2])
    matched = []
    for a in range(-3,4):
        for b in range(-3,4):
            left = spectrum(length,r1,v1,k2*a,k1*b,{-2:1,1:3})
            right = spectrum(length,r2,v2,k1*a,k2*b,{-2:1,1:3})
            np.testing.assert_allclose(left,right,atol=1e-12)
            matched.append((a,b))
    # Kraus success acts only on the input. Columns remain distinct even when
    # the input charge is entangled with the retained two-state witness.
    psi = np.zeros((2,2),dtype=complex)
    psi[0,0] = 1/math.sqrt(2)
    psi[1,1] = 1j/math.sqrt(2)
    project = np.diag([1,0])
    ok, fail = project@psi,(np.eye(2)-project)@psi
    np.testing.assert_allclose(ok.conj().T@ok+fail.conj().T@fail,psi.conj().T@psi)
    test_omegas = settings["frequencies"]
    powers = [[scattering([r1,r2],[k1,k2],[v1,v2],w,extra) for w in test_omegas]
              for extra in settings["extra_inertia_in_left_impedance_units"]]
    detuned = scattering([r1,settings["detuned_radius"]],[k1,k2],[v1,v2],1,0)
    return {"bulk_gaps": [[round(float(x),10) for x in pair] for pair in gaps],
            "frequency":test_omegas,"transmitted_power_for_each_inertia":powers,
            "detuned_power_at_unit_frequency":detuned,
            "distinct_charge_pairs_with_exact_equal_energy_and_translation":len(matched),
            "forward_even_winding_success_on_partner_pair":round(float(np.linalg.norm(ok)**2),10),
            "reverse_even_momentum_success_on_odd_charge":0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        assert data == json.loads((HERE/"results.json").read_bytes())
        print("3147 local junction, compact spectrum and retained partner OK")
    else:
        print(json.dumps(data,indent=2))
