"""Finite-acceptance and directional-calibration audit; no main imports."""
import argparse
import json
from pathlib import Path

import numpy as np


def boost(photons, velocity):
    gamma = 1/np.sqrt(1-np.dot(velocity, velocity))
    ev = photons[:, 1:] @ velocity
    energy = gamma*(photons[:, 0]+ev)
    parallel = (gamma**2/(gamma+1)*ev+gamma*photons[:, 0])[:, None]
    momenta = photons[:, 1:] + parallel*velocity
    assert np.allclose(np.linalg.norm(momenta, axis=1), energy)
    return np.column_stack([energy, momenta])


def result():
    a = 1.
    b = np.array([.17, -.23, .31])
    directions = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3)
    rest = np.column_stack([np.ones(4), directions])/4
    four_covector = np.r_[a,b]
    assert np.allclose(rest.sum(axis=0), [1,0,0,0])
    beta = 0.4
    sums, per_beam_maxima = [], []
    for axis in np.eye(3):
        pair = []
        for s in (1,-1):
            photons = boost(rest,s*beta*axis)
            total = photons.sum(axis=0)
            assert np.allclose(total[1:]/total[0],s*beta*axis)
            assert np.max(photons[:,0]) < 0.5
            per_beam_maxima.append(max(photons[:,0]))
            pair.append(np.sum(photons @ four_covector)/total[0])
        sums.append(pair)
    estimates = (np.array(sums)[:,0]-np.array(sums)[:,1])/(2*beta)
    assert np.allclose(estimates,b)
    eps = 1.e-3
    max_unc = np.sqrt(3)*eps/beta
    tilt, amplitude = np.radians(5), .1
    planar = np.column_stack([np.ones(4),[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0]]])/4
    def anisotropic_total(beam):
        return float(np.sum(beam[:,0]*(1+amplitude*(beam[:,3]/beam[:,0])**2)))
    assert np.isclose(anisotropic_total(planar),1)
    assert np.isclose(anisotropic_total(rest),1+amplitude/3)
    theory_slope = 2/299792458.
    read_slope = 6.23e-9
    reflectivity = .997
    angle_ratio = np.cos(np.radians(45))/np.cos(np.radians(7))
    return {"round":3100,"rest_null_space_for_b_dimension":3,
            "boost_speed_fraction":beta,"largest_actual_photon_energy_divided_by_M":max(per_beam_maxima),
            "bound_on_any_boosted_photon_E_divided_by_M":(1+beta)/(4*np.sqrt(1-beta**2)),
            "synthetic_directional_readings_normalized_by_total_energy":sums,
            "reconstructed_covector_directional_components":estimates.tolist(),
            "per_read_symmetric_box_error_example":eps,"worst_b_norm_error":max_unc,
            "fixed_plane_witness_excess_for_tetrahedron":anisotropic_total(rest)-1,
            "fixed_5_degree_band_max_witness_excess":amplitude*np.sin(tilt)**2,
            "NIST_force_per_effective_watt_fraction_of_2_over_c":read_slope/theory_slope,
            "NIST_normal_force_45_vs_7_deg_prediction_for_equal_power":angle_ratio,
            "NIST_R":reflectivity}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    target=Path(__file__).with_name("independent_results.json")
    def rounded(val):
        if isinstance(val, dict):
            return {k:rounded(v) for k,v in val.items()}
        if isinstance(val, list):
            return [rounded(v) for v in val]
        return float(format(val,".11g")) if isinstance(val,float) else val
    values=rounded(result())
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8"))==values
        print("3100 independent directional and finite-window checks passed")
    else:
        target.write_text(json.dumps(values,indent=2)+"\n",encoding="utf-8")

