"""Controlled order of a compensated transition and a two-packet exchange."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def branch_phases(eta1, eta2, initial_d, final_d, dressing):
    delta = final_d-initial_d
    relative = eta1-eta2
    # From |p,r> to |r,p>, with the same final internal sector in both orders.
    a = cmath.exp(1j*(delta*eta1-dressing*final_d*relative))
    b = cmath.exp(1j*(delta*eta2-dressing*initial_d*relative))
    return a*b.conjugate()


def flat_packet(center, halfwidth, delta):
    # The dressed branch is exactly the identity, including at negative rapidity.
    # Return its real-axis value without a platform-dependent signed zero.
    if delta == 0.0:
        return complex(1.0, 0.0)
    s = math.sin(delta*halfwidth)/(delta*halfwidth) if delta*halfwidth else 1
    return s*cmath.exp(1j*delta*center)


def calculate():
    initial_d, final_d = -.35, .65
    delta = final_d-initial_d
    width, positive_center = .1, math.pi/3
    results = {}
    errors = []
    for dressing in (0, 1):
        branch = []
        for direction in (-1, 1):
            center = direction*positive_center
            expected = flat_packet(center, width, (1-dressing)*delta)
            grid_n = 1001
            sample = 0j
            for k in range(grid_n):
                relative = center + width*((2*k+1)/grid_n-1)
                for common in (-.41,.28):
                    eta1, eta2 = common+relative/2, common-relative/2
                    z = branch_phases(eta1,eta2,initial_d,final_d,dressing)
                    sample += z/(2*grid_n)
                    # A common boost shifts both rapidities equally.
                    shifted = branch_phases(eta1+.37,eta2+.37,initial_d,final_d,dressing)
                    assert abs(z-shifted) < 2e-14
                    assert abs(math.cosh(eta1)+math.cosh(eta2)
                               -2*math.cosh(common)*math.cosh(relative/2)) < 2e-14
            errors.append(abs(expected-sample))
            branch.append({"direction":direction, "X":round(expected.real,12),
                           "Y_A_Bstar":round(expected.imag,12),
                           "P_at_positive_Y_A_Bstar":round((1+expected.imag)/2,12)})
        results[("same_bare_swap", "sector_dressed_swap")[dressing]] = branch
    assert max(errors) < 2e-9
    bare = results["same_bare_swap"]
    sign_difference = bare[1]["P_at_positive_Y_A_Bstar"]-bare[0]["P_at_positive_Y_A_Bstar"]
    assert .864 < sign_difference < .866
    assert all(item["P_at_positive_Y_A_Bstar"] == .5 for item in results["sector_dressed_swap"])
    # 0.02 radians for the differential phase of one loop, not per participant.
    phase_error = .02
    return {"hbar_c": "1,1", "mass":1, "initial_d":initial_d, "final_d":final_d,
            "positive_relative_rapidity_center":round(positive_center,12),
            "relative_rapidity_halfwidth":width, "accepted_branches":results,
            "bare_signed_probability_difference":round(sign_difference,12),
            "same_energy_orientation_blind_control_X":bare[0]["X"],
            "shared_response_error_rad":phase_error,
            "two_orientation_probability_difference_error_max":round(2*math.sin(phase_error/2),12),
            "quadrature_max_abs_error":round(max(errors),12)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(), ensure_ascii=False, indent=2)+"\n").encode("utf-8")
    dest = HERE / "independent_results.json"
    if args.check:
        if dest.read_bytes() != payload:
            raise SystemExit("stored results differ")
    else:
        dest.write_bytes(payload)
    print("2515 independent", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
