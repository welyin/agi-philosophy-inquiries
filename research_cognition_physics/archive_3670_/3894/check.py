"""A paired material control and a single tagged packet in a compensated shell."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def field_per_mass(r, z, cosine, gravity):
    """Axis acceleration of a mass moved from minus r*n to plus r*n."""
    displacement = r * cosine
    first = r*r + z*z - 2*z*displacement
    second = r*r + z*z + 2*z*displacement
    return gravity*((displacement-z)/first**1.5 + (displacement+z)/second**1.5)


def tagged_sample(r, L, q, gravity, ratio, nodes):
    u, weights = leggauss(nodes)
    cosine = (u+1)/2
    # p(x)=2x, x in [0,1]
    weights = weights*cosine
    center, near, far = [q*field_per_mass(r, z, cosine, gravity) for z in (0,L,2*L)]
    y, z = center-near, near-far
    residual = z-ratio*y
    return {
        "Y_mean": float(weights @ y), "Z_mean": float(weights @ z),
        "Y_single_sd": float(np.sqrt(weights @ (y-weights@y)**2)),
        "Z_single_sd": float(np.sqrt(weights @ (z-weights@z)**2)),
        "Z_minus_ratio_Y_single_sd": float(np.sqrt(weights @ (residual-weights@residual)**2))
    }


def extra_modes(r, L, amplitude, gravity):
    # Sigma perturbation has (2l+1) v_l P_l coefficients. Solve both nulls exactly.
    t = Fraction(str(r))/Fraction(str(L))
    v7 = -(4*t**3 + 6*t**5*Fraction(112,88))/(8*t**7 + 6*t**5*Fraction(75,88))
    v5 = (112+75*v7)/88
    v = {3: Fraction(1), 5: v5, 7: v7}
    assert -112 + 88*v5 - 75*v7 == 0
    def normalized_field(t_ratio):
        return sum((l+1)*a*t_ratio**l for l,a in v.items())
    assert normalized_field(t)==0
    z_offset = gravity*amplitude*float(normalized_field(t/2))/(2*L)**2
    return {
        "v_over_amplitude": {str(l): float(a) for l,a in v.items()},
        "min_background_sufficient_kg": amplitude*sum((2*l+1)*abs(float(a)) for l,a in v.items()),
        "outer_difference_shift_m_s2": z_offset,
        "hemisphere_change_and_Y_shift": [0,0]
    }


def calculate(c):
    q = float(read(c["pulse_result"])["emitted_local_J"])/c["light_m_s"]**2
    r = float(read(c["relay_geometry"])["relay_areal_radii_m"][c["inner_relay_index"]])
    s = float(read(c["receiver_radius"])["designed_radius"]["radius_m"])
    L = c["outer_probe_m"]
    assert r<s<L
    g = c["G_SI"]
    dipole = 4*q*r/3
    y0 = g*dipole*(1/r**3 - 1/s**3)
    y1 = g*dipole*(1/r**3 + 2/L**3)
    z1 = -7*g*dipole/(4*L**3)
    ratio = z1/y1
    sample = [tagged_sample(r,L,q,g,ratio,n) for n in c["quadrature_nodes"]]
    for check in sample:
        assert abs(check["Y_mean"]/y1-1)<3e-10 and abs(check["Z_mean"]/z1-1)<3e-10
    assert all(math.isclose(sample[0][k],sample[1][k],rel_tol=1e-9) for k in sample[0])
    contrast = c["trial_eta_contrast"]
    return {
        "radii_R_S_L_m": [r,s,L], "packet_equivalent_kg": q, "counterweight_per_trial_kg": q*r/s,
        "mean_inertial_dipole_of_inner_transfer_kg_m": dipole,
        "ordinary_reference_Y_m_s2": y0, "ordinary_reference_Z_m_s2": 0,
        "Y_per_unit_eta_contrast_m_s2": y1, "Z_per_unit_eta_contrast_m_s2": z1,
        "Z_change_over_Y_change": ratio, "difference_of_two_cavity_probes_for_pure_dipoles": 0,
        "synthetic_Y_at_registered_contrast_m_s2": y0+contrast*y1,
        "heldout_Z_m_s2": ratio*contrast*y1,
        "benchmark_over_unit_Z": c["force_benchmark_m_s2"]/abs(z1),
        "single_packet_tag_sampling_per_unit_eta": sample[0],
        "N_for_sampling_sd_under_relative_Z": math.ceil((sample[0]["Z_single_sd"]/(c["relative_sampling_width"]*z1))**2),
        "unlogged_ordinary_angle_modes": extra_modes(r,L,dipole/r,g)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate(read("inputs.json"))
    # Preserve physical small numbers and suppress insignificant BLAS roundoff.
    def stable(v):
        if isinstance(v,dict):
            return {k:stable(x) for k,x in v.items()}
        if isinstance(v,list):
            return [stable(x) for x in v]
        return float(f"{v:.10g}") if isinstance(v,float) else v
    result = stable(result)
    path = HERE/"results.json"
    if args.check:
        if read(path.name)!=result:
            raise SystemExit("3894 saved results differ")
        print("3894 verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
