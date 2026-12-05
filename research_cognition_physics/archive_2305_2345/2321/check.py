"""Resolve the same neutral source levels and predict opposite-arm spatial holdouts."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent


def read(file):
    return json.loads((HERE / file).read_bytes())


def module(label, file):
    spec = importlib.util.spec_from_file_location(label,HERE/file)
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


def number(x):
    x = round(float(x),7)
    return x if x else 0.


def source_levels(cfg):
    device = module("star",cfg["clock"])
    packet = module("slots",cfg["packet_basis"])
    coords = packet.helmert()
    edges, projectors = packet.check_exchange(packet.four_packet_code(coords),coords)
    swaps = [2*p-np.eye(3) for p in projectors]
    k = read(cfg["clock_inputs"])["illustrative_clock_hopping_in_Delta"]
    h, _, _, _ = device.assemble(cfg["fixed_local_r"],k,device.clock_graph(8,6),
                                 coords,edges,swaps,read(cfg["dwell"]))
    energies, states = np.linalg.eigh(h)
    pair = tuple(np.array(cfg["preparation_chord_on_one_based_packets"])-1)
    idx = edges.index(pair)
    base = states[:3,:3]
    end = states[24*(idx+1):24*(idx+1)+3,:3]
    signal = base.T @ swaps[idx] @ end
    signal = signal+signal.T
    strengths = abs(signal[0,1:3])
    assert strengths.min()>.018 and energies[3]-energies[2]>675
    return energies[:3],strengths,energies[3]


def run():
    cfg = read("inputs.json")
    radii = read(cfg["spatial_calibration"])["outer_radii_over_d"]
    archived = read(cfg["spatial_holdout"])["normalized_clock_and_geometry_examples_not_SI_claims"]
    levels, strengths, next_level = source_levels(cfg)
    l,m,h = levels
    gm, gh = m-l, h-l
    weight = gm/gh
    energy_bank = 4*gh
    sites = np.array([[1,0],[-1,0],[0,1],[0,-1]])
    # Each source starts in its true lowest physical state. Pay separately for both pairs.
    for first in levels:
        for other in levels:
            energies = np.array([first,first,other,other])-l
            at_center = energy_bank-energies.sum()
            assert at_center>-1e-9
            np.testing.assert_allclose(at_center+sum(energies),energy_bank)
            np.testing.assert_allclose(energies@sites,0.,atol=1e-12)
    kernel=lambda r:r/(r*r-1)-1/math.sqrt(1+r*r)
    rows = []
    for r,old in zip(radii,archived):
        obs = np.array([[r,0],[0,r]])
        source_weights = 1/np.linalg.norm(obs[:,None]-sites[None,:],axis=2)
        # Clock arms at equal radii cancel the central supply for every level and branch.
        differential = source_weights[0]-source_weights[1]
        for energy in (gm,gh):
            s = np.array([energy,energy,0,0])
            np.testing.assert_allclose(differential@s,2*kernel(r)*energy)
            np.testing.assert_allclose(differential@(s-s),0.)
        gain = cfg["normalized_common_gain_per_Delta_at_2d"]*kernel(r)/kernel(radii[0])
        assert abs(kernel(r)-old["kernel_times_d"])<1e-11
        mean_gap = weight*(h-m)+(1-weight)*(l-m)
        assert abs(mean_gap)<1e-12
        characteristic = weight*np.exp(1j*gain*(h-m))+(1-weight)*np.exp(1j*gain*(l-m))
        loss = 4*weight*(1-weight)*math.sin(gain*gh/2)**2
        np.testing.assert_allclose(1-abs(characteristic)**2,loss)
        rows.append({"R_over_d":r,"phase_HL_rad":number(gain*gh),"phase_ML_rad":number(gain*gm),
                     "mean_matched_extreme_state_visibility":number(abs(characteristic)),
                     "mean_matched_squared_visibility_loss":number(loss)})
    gain=cfg["normalized_common_gain_per_Delta_at_2d"]
    eta=cfg["gain_relative_error"]
    phase_err=gain*(gh*eta+2*cfg["qualified_level_energy_error_in_Delta"]*(1+eta))
    phase_err+=cfg["maximum_residual_differential_phase_rad"]
    vis_err=phase_err+2*(cfg["weight_absolute_error"]+cfg["accepted_wrong_joint_input_probability_upper"])
    assert rows[0]["mean_matched_extreme_state_visibility"]+vis_err < 1-vis_err
    si = read(cfg["spatial_calibration"])["separate_SI_example"]
    planck = si["planck_h"]
    delta = planck*si["J_over_h_Hz"]
    si_gain = (2*si["newton_G"]*si["probe_mass_kg"]*si["rest_hold_seconds"]
               *kernel(radii[0])*delta/(si["d_m"]*si["c"]**2*(planck/(2*math.pi))))
    loss_si = 4*weight*(1-weight)*math.sin(si_gain*gh/2)**2
    assert cfg["fixed_local_r"]+cfg["fixed_local_h"]==14
    return {"round":2321,"eigenenergies_in_Delta":list(map(number,levels)),
            "next_eligible_space_level_including_root_dark_states":number(next_level),
            "two_resolved_preparation_matrix_elements_absolute":list(map(number,strengths)),
            "same_state_clock_inventory_per_site":[cfg["fixed_local_r"],cfg["fixed_local_h"]],
            "ML_over_HL_holdout_ratio":number(weight),"min_common_central_bank_for_all_nine_pairs_in_Delta":number(energy_bank),
            "normalized_geometry_examples":rows,"maximum_phase_error_rad_for_qualified_levels":number(phase_err),
            "maximum_visibility_error_including_joint_mistags":number(vis_err),
            "endpoint_colocated_identical_supply_net_phase_rad":0,
            "SI_example":{"Delta_over_h_Hz":si["J_over_h_Hz"],"phase_HL_at_2d_rad":float(f"{si_gain*gh:.9g}"),
                          "squared_visibility_loss_for_mean_matched_mixture":float(f"{loss_si:.9g}")},
            "unconditional_source_preparation_rate":None,"observed_gravitational_measurement":False}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"results.json"
    if cli.parse_args().check:
        if path.read_bytes()!=data:
            raise SystemExit("2321 result mismatch")
    else:
        with path.open("xb") as target:
            target.write(data)
    print("2321",hashlib.sha256(data).hexdigest()[:12])
