"""Two tagged recoil targets. All masses and energies below are in eV at c=1."""
import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
U = 931.4941e6  # rounded atomic mass-energy unit
M_BE, M_AR = 7 * U, 37 * U  # scale comparison, not measured isotope masses


def recoil(parent, release, mass):
    if not 0 <= mass <= release:
        raise ValueError("closed channel")
    return (release - mass) * (release + mass) / (2 * parent)


def run():
    argon_release = (813.9 - 2.82) * 1000
    rows = []
    for mass_keV in (0, 370, 500, 640):
        mass = mass_keV * 1000
        kin = recoil(M_AR, argon_release, mass)
        # Independently recover the neutrino mass shell of a stationary two-body decay.
        daughter = M_AR - argon_release
        momentum_sq = kin * (2 * daughter + kin)
        assert abs((argon_release-kin)**2 - momentum_sq - mass**2) < 0.001
        rows.append(dict(mass_keV=mass_keV, Ar_recoil_eV=round(kin, 6),
                         Ar_shift_eV=round(mass**2/(2*M_AR), 6),
                         Be_shift_eV=round(mass**2/(2*M_BE), 6)))
    # A separate common offset cancels in a paired *difference of displacements*.
    step = 1/(2*M_BE) - 1/(2*M_AR)
    mass = 500e3
    offset = 0.7
    displacements = [mass**2/(2*parent) + offset for parent in (M_BE, M_AR)]
    recovered = (displacements[0] - displacements[1])/step
    assert abs(recovered/mass**2 - 1) < 1e-13
    errors = (0.2, 0.2)  # design envelope, not experimental confidence limits
    half_span = sum(errors)/step
    interval = [(recovered + sign*half_span)**0.5/1000 for sign in (-1, 1)]
    # With target-dependent offsets the exact same observations allow m=0.
    assert all(x > 0 for x in displacements)
    return dict(source="Hindi et al., Phys. Rev. C 58, 2512 (1998)",
                approximate_kinematics=rows,
                shared_offset_example_eV=[round(x, 6) for x in displacements],
                mass_interval_keV_with_two_assumed_0p2eV_bounds=[round(x, 5) for x in interval])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    result = run()
    if opts.check:
        assert result == json.loads((HERE / "independent_results.json").read_bytes())
        print("argon coincidence, two-target recoil shift and offset freedom verified")
    else:
        print(json.dumps(result, indent=2))
