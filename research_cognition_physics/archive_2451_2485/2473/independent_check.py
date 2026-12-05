"""Read-only model of a proposed two-control calibration on the Rosi atom gradiometer."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIGNS = list(itertools.product((-1., 1.), repeat=2))


def contrasts(phases):
    signs = np.array(SIGNS)
    return np.array([np.mean(phases), signs[:,0]@phases/4,
                     signs[:,1]@phases/4, (signs[:,0]*signs[:,1])@phases/4])


def correct(h):
    return h[0] - h[1]*h[2]/h[3]


def generate():
    # Measured timing and approximate k, quoted curvature-phase uncertainty.
    target, published_sigma = .5533, .0006
    k, duration = 16e6, .160
    coeff = 2*k*duration**2
    rot, vel = 40e-6, .010
    res_rot, res_vel = 8e-6, .0002
    phases = np.array([target + coeff*(res_rot + i*rot)*(res_vel+j*vel) for i,j in SIGNS])
    h = contrasts(phases)
    assert abs(correct(h)-target) < 1e-14
    # Extra setting at half positive rotation and reversed half velocity.
    r, v = .5, -.5
    holdout = h[0]+r*h[1]+v*h[2]+r*v*h[3]
    assert abs(holdout-(target+coeff*(res_rot+r*rot)*(res_vel+v*vel))) < 1e-14
    eps = .00045
    _, ri, vi, mix = h
    bound = eps + eps*(abs(ri)+abs(vi)+eps)/(abs(mix)-eps) + abs(ri*vi)*eps/(abs(mix)*(abs(mix)-eps))
    # Enumerate error corners as numerical checks, not a proof that extrema are corners.
    corners = [abs(correct(contrasts(phases+eps*np.array(s)))-target)
               for s in itertools.product((-1.,1.), repeat=4)]
    assert max(corners) < bound < published_sigma
    # Two-dimensional horizontal controls need to probe both signed cross components.
    anti = np.array([[0.,1.],[-1.,0.]])
    r0 = np.array([8e-6, -5e-6])
    u0 = np.array([.0006,.0002])
    R = np.array([[40e-6, 5e-6],[3e-6,30e-6]])
    V = np.array([[.002,-.006],[.010,.001]])
    mixed = coeff*R.T@anti@V
    row = coeff*R.T@anti@u0
    col = coeff*V.T@anti.T@r0
    corr2 = col@np.linalg.solve(mixed, row)
    assert abs(corr2-coeff*r0@anti@u0) < 1e-14
    # Even under a nominal mirror split; one-axis family has an unobserved pair.
    bias = .001
    hidden_omega, hidden_du = 1e-5, -bias/(coeff*1e-5)
    for i,j in SIGNS:
        first = target+coeff*(res_rot+i*rot)*(res_vel+j*vel)
        alt = target-bias + coeff*(np.array([res_rot+i*rot,hidden_omega])@
                  anti@np.array([hidden_du,res_vel+j*vel]))
        assert abs(first-alt)<1e-14
    return dict(source="G. Rosi et al., PRL 114, 013001 (2015)", source_phase_rad=target,
                source_sigma_rad=published_sigma,k_eff_per_m=k, pulse_spacing_s=duration,
                coeff_rad_per_m_s2=coeff,
                omega_times_second_velocity_for_one_quoted_sigma=published_sigma/coeff,
                second_velocity_at_residual_10_microrad_s_m_per_s=published_sigma/(coeff*1e-5),
                illustrative_four_phases_rad=phases.tolist(), illustrative_H0_Hrot_Hvel_Hmixed_rad=h.tolist(),
                recovered_nonrotational_phase_rad=correct(h), half_command_blind_phase_rad=holdout,
                error_on_each_phase_rad=eps, rigorous_bound_on_recovered_phase_rad=bound,
                largest_error_on_enumerated_corners_rad=max(corners),
                two_dimensional_mixed_control_matrix_rad=mixed.tolist(),
                two_dimensional_removed_bias_rad=corr2,
                hidden_axis_example=dict(phase_rad=bias,hidden_rate_rad_per_s=hidden_omega,
                                         hidden_velocity_second_difference_m_per_s=hidden_du))


def tidy(value):
    if isinstance(value, dict):
        return {k:tidy(v) for k,v in value.items()}
    if isinstance(value, list):
        return [tidy(v) for v in value]
    return round(float(value),14) if isinstance(value,(float,np.floating)) else value


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    output = json.dumps(tidy(generate()),indent=2) + "\n"
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_text(encoding="utf8") != output:
            raise SystemExit("results differ")
    else:
        path.write_text(output,encoding="utf8")
    print("2473 independent OK", hashlib.sha256(output.encode()).hexdigest()[:12])
