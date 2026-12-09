"""Two incident angular channels at fixed total count noise in the 70 nm particle."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def compound_counts(target_total, target_diff):
    # Poisson clusters of 2 or 3 almost simultaneous narrow-band photons.
    # Each cluster either shares a single +/- direction, or assigns it independently.
    prob3=(2*target_total-4)/(5-target_total)
    locked=(target_diff-1)/(target_total-1)
    assert 0<=prob3<=1 and 0<=locked<=1
    second=np.zeros((2,2))
    mean=np.zeros(2)
    for j,pj in [(2,1-prob3),(3,prob3)]:
        for nplus in range(j+1):
            prob=pj*((1-locked)*math.comb(j,nplus)*0.5**j
                     + locked*0.5*int(nplus==0 or nplus==j))
            counts=np.array([nplus,j-nplus])
            mean+=prob*counts
            second+=prob*np.outer(counts,counts)
    # Over a Poisson number of independent clusters the covariance is the
    # uncentred one-cluster second moment times cluster rate.
    norm=second/mean.sum()
    plus,minus=np.array([1,1]),np.array([1,-1])
    assert np.allclose([plus@norm@plus, minus@norm@minus],[target_total,target_diff])
    return prob3,locked,norm


def calculate():
    cfg=read(HERE/"inputs.json")
    sphere=read(HERE/cfg["measured_particle"])
    material=read(HERE/cfg["species_reference"])
    centre,width=np.array(sphere["position_temperature_intercepts_K_per_s"]).T
    x,y,z=centre
    sin2=cfg["q_sin_squared"]
    assert sin2 <= cfg["NA"]**2
    prefactor=5*x
    common=(z/prefactor-.4)/(1-sin2)
    split=(y/prefactor-.4)/sin2
    optimal_F=(y+z)/prefactor-.8
    optimal_sin2=(y/prefactor-.4)/optimal_F
    assert 0<optimal_sin2<cfg["NA"]**2
    assert abs(z-prefactor*(.4+(1-optimal_sin2)*optimal_F))<1e-12
    _,r_at_opt,cov_at_opt=compound_counts(optimal_F,optimal_F)
    assert r_at_opt==1 and abs(cov_at_opt[0,1])<1e-13
    prediction=prefactor*(.4+sin2)
    independent_range=5*(centre[0]+np.array([-1.,1.])*width[0])*(.4+sin2)
    gap_one_box=centre[1]-width[1]-independent_range[1]
    assert gap_one_box>0
    mixed_single_scalar=y-2*x
    axisymmetric_two_box_lower=y-2*width[1]-2*(x+2*width[0])
    assert axisymmetric_two_box_lower>0
    pr, locked, cov=compound_counts(common,split)
    pr0, locked0, cov0=compound_counts(common,1)
    assert abs(pr0-pr)<1e-12 and locked0==0
    assert abs(cov[0,1]-(common-split)/4)<1e-12
    si=material["SI"]; h,c,kb=(si[k] for k in ("h_J_s","c_m_per_s","kB_J_per_K"))
    density=material["silica"]["density_kg_per_m3"]
    radius_nm,dr=sphere["sample_radius_nm"]
    photon_p=h/(cfg["wavelength_nm"]*1e-9)
    photon_E=photon_p*c
    def flux(radius):
        mass=density*4*np.pi/3*(radius*1e-9)**3
        # Thermal motion temperature is <m omega^2 q^2>/k_B; after
        # phase mixing k_B dot(T) equals dot(E_kin+E_pot), not 2 k_B dot(T).
        return 2*mass*kb*x/(.2*photon_p**2)
    rates=[flux(r) for r in [radius_nm-dr,radius_nm,radius_nm+dr]]
    rin=10**(np.array(cfg["reported_one_sided_RIN_dB_per_Hz"],float)/10)
    # One-sided excess fractional-intensity spectral density (per Hz).
    # Poisson white level 2 / R; independently thinned marks preserve
    # the classical fractional intensity spectrum under fixed coupling.
    flux_from_rin=np.sort(2*(common-1)/rin)
    matching_radii=radius_nm*np.cbrt(flux_from_rin/rates[1])
    return dict(sharp_NA_feasible_two_lobe_solution=dict(
                    smallest_possible_max_of_sum_and_split_F=round(optimal_F,9),
                    selected_sin_squared=round(optimal_sin2,9),
                    selected_angle_deg=round(math.degrees(math.asin(math.sqrt(optimal_sin2))),7),
                    numerical_aperture_used=round(math.sqrt(optimal_sin2),8),
                    normalized_lobe_cross_covariance=round(float(cov_at_opt[0,1]),9)),
                sin_squared_theta=sin2,total_F_from_x_z=round(common,9),
                independent_angular_marks_y_prediction=round(prediction,7),
                independent_marks_one_box_y_prediction=np.round(independent_range,7).tolist(),
                y_one_box_gap_K_s=round(gap_one_box,7),
                axisymmetric_scalar_only_y_minus_2x_at_center_and_two_boxes=np.round([mixed_single_scalar,axisymmetric_two_box_lower],8).tolist(),
                split_F_from_heldout_y=round(split,9),true_redistribution_check=dict(
                    triple_cluster_probability=round(pr,9),direction_locked_probability=round(locked,9),
                    normalized_lobe_count_covariance=np.round(cov,9).tolist(),
                    common_process_independent_marks_covariance=np.round(cov0,9).tolist()),
                x_inferred_scattered_flux_1e13_per_s=np.round(np.array(rates)/1e13,7).tolist(),
                nominal_scattered_power_uW=round(rates[1]*photon_E*1e6,6),
                nominal_required_excess_RIN_dB_per_Hz=round(10*math.log10(2*(common-1)/rates[1]),5),
                if_total_RIN_were_exact_scattered_excess_required_flux_1e13_per_s=np.round(flux_from_rin/1e13,6).tolist(),
                corresponding_power_uW=np.round(flux_from_rin*photon_E*1e6,6).tolist(),
                matching_radii_nm_only_when_all_other_inputs_nominal=np.round(matching_radii,4).tolist(),
                scope="two identified incoherent angular marks and a common flat trap-band drive; optical covariance predictions and flux estimates are not acquired count or mass data")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result=calculate()
    target=HERE/"results.json"
    if p.parse_args().check:
        assert read(target)==result
    else:
        with target.open("x",encoding="utf8",newline="\n") as out:
            out.write(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(result))
