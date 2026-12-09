"""Independently invert the published motional pair and test angular identifiability."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def compute():
    # Paper-provided approximate work points. This is not a fit of figure pixels.
    planck = 6.62607015e-34
    mass = 138 * 1.66053906660e-27
    wavelength = 493e-9
    trap_hz = 1.02e6
    pair_hz = 310.0
    phase_gradient = 4*math.pi/wavelength
    stiffness = mass*(2*math.pi*trap_hz)**2
    curvature_amplitude = mass*(2*math.pi)**2*trap_hz*pair_hz
    central, far, near = [math.cos(math.radians(angle)) for angle in (54, 74, 34)]
    high_ray_probability = (central**2-far**2)/(near**2-far**2)
    low_mean = (1-high_ray_probability)*far + high_ray_probability*near
    second = (1-high_ray_probability)*far**2 + high_ray_probability*near**2
    assert math.isclose(second, central**2)
    assert math.isclose(low_mean, (central**2+far*near)/(far+near))
    def quadratic_test(axis_degrees):
        projections = [math.cos(math.radians(axis_degrees-ray))**2 for ray in (0,20,-20)]
        return [projections[0], high_ray_probability*projections[1]+(1-high_ray_probability)*projections[2]]
    assert math.isclose(*quadratic_test(144))
    energy = curvature_amplitude/(phase_gradient*central)**2
    force = [phase_gradient*energy*value for value in (central,low_mean)]
    source_shapes = []
    for mirror_phase in (.0, .4, math.pi/2, 2.7):
        def shape(position, rays):
            return -sum(w*math.sin(mirror_phase+phase_gradient*c*position)
                        for w,c in rays)
        rays_a = [(1.,central)]
        rays_b = [(high_ray_probability,near),(1-high_ray_probability,far)]
        step = 1e-11
        line = []
        for rays in (rays_a,rays_b):
            value = shape(0,rays)
            slope = (shape(step,rays)-shape(-step,rays))/(2*step)
            curvature = (shape(step,rays)+shape(-step,rays)-2*value)/step**2
            line.append([value, -slope/phase_gradient, curvature/phase_gradient**2])
        assert abs(line[0][0]-line[1][0]) < 1e-14
        assert abs(line[0][2]-line[1][2]) < 2e-8
        source_shapes.append(line)
    bushev_hz = .015*15.4e6/2
    bushev_energy = planck * .07*bushev_hz
    axial_pair = bushev_energy*phase_gradient**2/(mass*(2*math.pi)**2*trap_hz)
    return dict(
        inferred_mode_curvature_N_per_m=curvature_amplitude,
        illustrative_axis_projections=[near,central,far],
        high_projection_weight=high_ray_probability,
        projected_first_moments=[central,low_mean],
        common_second_moment=second,
        orthogonal_in_plane_second_moments=quadratic_test(144),
        independent_rotated_nine_degree_second_moments=quadratic_test(9),
        force_ratio_two_rays_over_central=low_mean/central,
        predicted_mode_force_N=force,
        predicted_equilibrium_displacements_pm=[1e12*f/stiffness for f in force],
        conditioned_energy_over_h_Hz=energy/planck,
        normalized_potential_force_curvature_finite_difference=source_shapes,
        bushev_typical_excited_shift_over_h_Hz=bushev_hz,
        bushev_typical_population_weighted_shift_over_h_Hz=.07*bushev_hz,
        bushev_typical_collinear_pair_Hz=axial_pair,
        bushev_typical_single_axial_beam_projected_pair_Hz=axial_pair*central**2,
        wilson_green_branch_shift_over_h_Hz_at_effective_eps=[
            eps*15.1e6/2 for eps in (.016,.020,.032)],
        round_trip_delay_ns=1e9*.5/299792458,
        mechanical_round_trip_phase_rad=2*math.pi*trap_hz*.5/299792458,
    )


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-28)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = compute()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert same(result,json.loads(path.read_text(encoding="utf8")))
        print("3406 paired stiffness, optical moment ambiguity and source values verified.")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
