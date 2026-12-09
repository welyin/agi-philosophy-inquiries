"""Transfer a published Rb calibration to independent Cs arm-separation groups."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def readout_from_transfer(src, cs, const):
    rad, height = src["radial_distance_m"], src["upper_probe_height_m"]
    arm = cs["separations_data"][-1][0]*1e-6
    layers = list(zip(src["layer_positions_in_s"], src["energy_changes_in_units"]))
    weights = [(idx*src["s_m"], weight*src["energy_unit_J"]) for idx,weight in layers]
    assert abs(sum(w for _,w in weights))<1e-15
    assert abs(sum(z*w for z,w in weights))<1e-15
    scale = const["G"]/const["c_m_s"]**2
    def acceleration(z):
        ans = 0.
        for z0, weight in weights:
            near = math.hypot(rad, z-z0-arm/2)
            far = math.hypot(rad, z-z0+arm/2)
            ans -= scale*weight*2*(z-z0)/(near*far*(near+far))
        return ans
    def channel(offset):
        ap, am = acceleration(height+offset), acceleration(-height+offset)
        return ((ap-am)/2,(ap+am)/2)
    odd, even = channel(0)
    assert abs(odd) < abs(even)*1e-13
    leak, shifted_even = channel(src["common_misalignment_m"])
    return dict(arm_um=arm*1e6, odd_elevator_m_s2_per_one_J=odd,
                even_elevator_m_s2_per_one_J=even,
                shifted_odd_m_s2_per_one_J=leak, shifted_even_m_s2_per_one_J=shifted_even,
                shifted_odd_to_ideal_even_magnitude=abs(leak/even))


def run():
    data = load(HERE/"inputs.json")
    rb, cs, constants = data["rubidium"],data["cesium"],data["SI"]
    rb_raw = load(HERE/rb["raw_archive"])
    locations = {v["Rx_m"]: v for v in load(HERE/rb["geometry_archive"])["locations"]}
    def difference(lower,upper):
        l,u = locations[lower],locations[upper]
        obs = u["mean_W_U_L_rad"][0]-l["mean_W_U_L_rad"][0]
        model = u["nominal_geometry_W_U_L_rad"][0]-l["nominal_geometry_W_U_L_rad"][0]
        width = sum(v["one_marginal_per_row_radii"][0] for v in (l,u))
        return dict(observed=obs, model=model, raw_marginal_halfwidth=width, gain=obs/model)
    low,high = rb["calibration_heights_m"]
    pos = difference(low,high)
    control = difference(rb["profile_control_m"],low)
    gain = pos["gain"]
    gain_width = pos["raw_marginal_halfwidth"]/abs(pos["model"])
    field,width = cs["source_field_nm_s2"]
    width += cs["distant_field_abs_cap_nm_s2"]
    predicted = gain*field
    intervals = [(gain-gain_width)*(field-width),(gain+gain_width)*(field+width)]
    # Independent-statistic diagnostic only: source trajectory model is approximate.
    raw = rb_raw["rows"]
    design = np.array([[1, locations[row[0]]["nominal_geometry_W_U_L_rad"][0]] for row in raw])
    obs = np.array([r[2] for r in raw])
    err = np.array([r[3] for r in raw])
    fit = np.linalg.lstsq(design/err[:,None],obs/err,rcond=None)[0]
    chi2 = float(np.sum(((design@fit-obs)/err)**2))
    const_a_boxes, phase_boxes = [], []
    points = []
    hbar = constants["h_Js"]/(2*math.pi)
    for separation, measured, stat in cs["separations_data"]:
        conversion = constants["m_Cs_kg"]*cs["hold_s"]*separation*1e-6*1e-9/hbar
        # Give each group the whole published overall systematic as a stress input.
        halfwidth = stat+cs["systematic_nm_s2"]
        const_a_boxes.append((measured-halfwidth,measured+halfwidth))
        phase_boxes.append(((measured-halfwidth)*conversion,(measured+halfwidth)*conversion))
        points.append(dict(arm_um=separation, predicted_rad=predicted*conversion,
                           observed_equivalent_rad=measured*conversion, statistical_width_rad=stat*conversion))
    overlap_a = [max(p[0] for p in const_a_boxes), min(p[1] for p in const_a_boxes)]
    gap_phase = max(p[0] for p in phase_boxes)-min(p[1] for p in phase_boxes)
    assert overlap_a[0] < overlap_a[1] and gap_phase > 0
    return dict(positive_Rb_pair=pos, mixed_sign_Rb_pair=control,
                joint_positive_pair_gain_marginal_box=[gain-gain_width,gain+gain_width],
                Cs_prediction_nm_s2=predicted, positive_pair_Cs_prediction_outer_box_nm_s2=intervals,
                all_Rb_affine_fit=dict(offset=float(fit[0]),gain=float(fit[1]),chi2_diagonal=chi2,dof=len(raw)-2,
                                       predicted_Cs_nm_s2=float(fit[1]*field)),
                source_parity_phase_comparisons=points, fixed_acceleration_stress_intersection_nm_s2=overlap_a,
                fixed_phase_stress_boxes_rad=phase_boxes, fixed_phase_gap_rad=gap_phase,
                clock_equivalent_fraction_9p4um=predicted*1e-9*points[-1]["arm_um"]*1e-6/constants["c_m_s"]**2,
                candidate_transfer=readout_from_transfer(data["balanced_transfer"],cs,constants))


def agree(v,w):
    if isinstance(v,dict):
        return v.keys()==w.keys() and all(agree(x,w[k]) for k,x in v.items())
    if isinstance(v,(list,tuple)):
        return len(v)==len(w) and all(agree(x,y) for x,y in zip(v,w))
    return math.isclose(v,w,rel_tol=5e-11,abs_tol=1e-40)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    out = run()
    if parser.parse_args().check:
        assert agree(out,load(HERE/"results.json"))
        print("3073 independent source transfer, arm separation and balanced energy parity checks passed")
    else:
        print(json.dumps(out,indent=2))
