"""Three-dimensional independent stencil, periodic tail, and species recoil tests."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def second(field, axis):
    return np.roll(field, 1, axis) + np.roll(field, -1, axis) - 2*field


def periodic_cell(size):
    center = np.zeros((size, size, size))
    center[0, 0, 0] = 1.
    variations = [second(center, i) for i in range(3)]
    target = variations[0]
    frequencies = 4*np.sin(np.pi*np.fft.fftfreq(size))**2
    spectrum = (frequencies[:, None, None] + frequencies[None, :, None]
                + frequencies[None, None, :])
    inv_source = np.fft.fftn(target)
    inv_source[0, 0, 0] = 0
    spectrum[0, 0, 0] = 1
    scalar = np.fft.ifftn(inv_source / spectrum).real
    scalar_error = np.max(np.abs(-sum(second(scalar, i) for i in range(3))-target))
    diagonal = [center/2, -center/2, -center/2]
    trace = sum(diagonal)
    curvature = sum(second(diagonal[i]-trace, i) for i in range(3))
    tensor_error = np.max(np.abs(curvature-target))
    signed_coordinates = np.arange(size)
    signed_coordinates[signed_coordinates > size//2] -= size
    q = signed_coordinates[:, None, None]**2-signed_coordinates[None, :, None]**2
    moment = np.sum(target*q)
    shell_moment = np.sum(sum(variations)*q)
    assert moment == 2 and shell_moment == 0 and tensor_error == 0
    assert scalar_error < 2e-14
    positions = [3, size//4, size//2]
    return dict(size=size, scalar_residual=float(scalar_error), tensor_residual=float(tensor_error),
                axial_source_harmonic_moment=float(moment), shell_harmonic_moment=float(shell_moment),
                distant_readout=[{"radius":r, "s_x_minus_s_y":float(scalar[r,0,0]-scalar[0,r,0])}
                                 for r in positions])


def species_and_partner():
    # Positive energy from three packets A and two packets B at the opposed x ports.
    a, b = 2, 3
    count_a, count_b = 3, 2
    plus, minus = count_a*a, count_b*b
    assert plus == minus
    pointer = np.zeros(10)
    pointer[0:8] = 1/math.sqrt(8)
    shifted = np.zeros(10)
    shifted[1:9] = 1/math.sqrt(8)
    eta = float(pointer @ shifted)
    return dict(energy_gap_A=a, energy_gap_B=b, outgoing_packet_count_plus_x=count_a,
                outgoing_packet_count_minus_x=count_b,
                two_axis_endpoint_energies=[plus, minus], x_dipole=plus-minus,
                axial_quadratic_harmonic_moment=plus+minus,
                partner_bell_fidelity_unchanged_spectator=1,
                partner_bell_fidelity_distinguishable_records=0.5,
                overlapping_pointer_eta=eta,
                overlapping_pointer_bell_fidelity=(1+eta)/2,
                optimal_pointer_distinguishability=math.sqrt(1-eta**2))


def agree(x, y):
    if isinstance(x, dict):
        return x.keys()==y.keys() and all(agree(v, y[k]) for k,v in x.items())
    if isinstance(x, list):
        return len(x)==len(y) and all(agree(v, w) for v,w in zip(x, y))
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-14)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = dict(periodic_cells=[periodic_cell(n) for n in (31, 63)],
                  species_and_partner=species_and_partner())
    if parser.parse_args().check:
        assert agree(result, json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3063 scalar-tail, local tensor curvature and quantum-record comparisons passed")
    else:
        print(json.dumps(result, indent=2))
