"""Virgo O4 source swap and finite mirror angular holdout. Offline; Python + NumPy."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent


def cylinder_grid(radius, length, n, count):
    """Uniform volume cylinder, coordinates axial, transverse, vertical."""
    nodes, weights = leggauss(n)
    radial = radius * np.sqrt((1 + nodes) / 2)
    angles = np.arange(count) * (2 * np.pi / count)
    h, r, a = np.meshgrid(length * nodes / 2, radial, angles, indexing="ij")
    weights3 = (weights[:, None, None] * weights[None, :, None]
                * np.ones(count) / (4 * count))
    return tuple(v.ravel() for v in (h, r*np.cos(a), r*np.sin(a), weights3, a))


class Harmonic:
    """Signed longitudinal 2f response of the supported-mirror center of mass."""
    def __init__(self, cfg, grid, point=False):
        g = cfg["source_o4"]["geometry"]
        self.g = g
        n, count = grid
        self.phi = math.radians(g["phi_deg"])
        c, s = math.cos(self.phi), math.sin(self.phi)
        self.beam = c, -s
        self.rotor = cylinder_grid(g["rotor_diameter_m"]/2, g["sector_axial_length_m"], n, count)
        mirror = cfg["mirror"]
        if point:
            self.mirror = tuple(np.array([v]) for v in (0., 0., 0., 1.))
        else:
            h, r, z, weights, _ = cylinder_grid(mirror["diameter_m"]/2, mirror["thickness_m"], n, count)
            self.mirror = h*c + r*s, -h*s + r*c, z, weights

    def value(self, angle_deg, distance):
        h, r, z, weights, azimuth = self.rotor
        mx, my, mz, mw = self.mirror
        c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
        sx, sy = distance + r*c - h*s, r*s + h*c
        weighted = weights * np.cos(2*azimuth)
        bx, by = self.beam
        total = 0.
        for start in range(0, len(h), 60):
            chunk = slice(start, start+60)
            dx = sx[chunk, None] - mx
            dy = sy[chunk, None] - my
            dz = z[chunk, None] - mz
            kernel = (bx*dx + by*dy) / (dx*dx + dy*dy + dz*dz)**1.5
            total += np.sum(weighted[chunk, None] * mw * kernel)
        return float(total)

    def scan(self, cfg, distance):
        g = self.g
        nominal = self.value(g["nominal_twist_deg"], distance)
        def relative(angle):
            return self.value(angle, distance) / nominal
        lo, hi = 88., 92.
        initial_sign = relative(lo)
        assert initial_sign * relative(hi) < 0
        for _ in range(25):
            middle = (lo + hi) / 2
            if relative(middle) * initial_sign > 0:
                lo = middle
            else:
                hi = middle
        zero = (lo + hi)/2
        center = g["measured_null_setpoint_deg"]
        tolerance = g["setpoint_tolerance_deg"]
        return {
            "zero_deg": round(zero, 6),
            "at_angle_tolerance_endpoints_and_center": [round(relative(angle), 8)
                for angle in (center-tolerance, center, center+tolerance)],
            "at_proposed_offsets_from_setpoint": [round(relative(center+x), 8)
                for x in cfg["numerics"]["probe_displacements_deg"]],
            "at_90_deg": round(relative(90), 8) + 0.0
        }


def run():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    g = cfg["source_o4"]["geometry"]
    swap = cfg["swap"]
    b, a = swap["reported_far_near_offset_pct"]
    sb, sa = swap["stat_pct"]
    theoretical = swap["geometry_model_hinj_table93"]
    model_ratio = (theoretical["far_after"]/theoretical["near_after"]
                   / (theoretical["far_before"]/theoretical["near_before"]))
    assert b < 0 < a and theoretical["near_after"] == theoretical["near_before"]
    scans = {}
    grids = cfg["numerics"]["grid_checks"]
    for label, d in (("near", g["near_m"]), ("far", g["far_m"])):
        coarse, refined = [Harmonic(cfg, grid).scan(cfg, d) for grid in grids]
        assert abs(refined["zero_deg"] - coarse["zero_deg"]) < .002
        scans[label] = refined
        scans[label]["coarse_zero_deg"] = coarse["zero_deg"]
    scans["point_near"] = Harmonic(cfg, grids[-1], point=True).scan(cfg, g["near_m"])
    assert abs(scans["point_near"]["zero_deg"] - 90.) < 2e-6
    assert 89.5 < scans["near"]["zero_deg"] < 89.9
    near_ends = scans["near"]["at_angle_tolerance_endpoints_and_center"]
    assert min(near_ends) < 0 < max(near_ends)
    assert max(map(abs,near_ends)) < .002
    assert scans["far"]["zero_deg"] > scans["near"]["zero_deg"]
    site_gap = abs(scans["near"]["at_90_deg"] - scans["far"]["at_90_deg"])
    assert site_gap > .00080
    # Rounded published offsets are relative percentages; the additive contrast is convention-free.
    diff = round(a-b, 6)
    reconstruction = (1+a/100)/(1+b/100)
    assert .51 < model_ratio < .52 and .2 < diff < .22
    return {
        "round": 2299, "angular_model": scans,
        "proposed_phase_registered_coaxial_transfer": {
            "signed_near_minus_far": -round(site_gap, 8),
            "unresolved_absolute_error_per_normalized_channel_tubes_touch": round(site_gap/4, 9),
            "angular_separation_of_near_and_far_zeroes_deg": round(
                scans["far"]["zero_deg"] - scans["near"]["zero_deg"], 6)
        },
        "o4b_source_exchange": {
            "reported_offset_change_percentage_points": diff,
            "one_marginal_stat_width_each_box_pp": [round(diff-sb-sa, 6), round(diff+sb+sa, 6)],
            "possible_stat_sd_pp_without_covariance": [round(abs(sa-sb), 6), round(sa+sb, 6)],
            "independent_stat_sd_pp_if_applicable": round(math.hypot(sa,sb), 7),
            "table93_predicted_far_near_double_ratio": round(model_ratio, 9),
            "relative_gain_if_ratio_normalized_to_near": round(reconstruction, 9),
            "equal_opposite_period_residual_if_stationary_law_pp": [-diff/2, diff/2],
            "post_offset_over_post_sys_only": round(a/swap["post_far_minus_near_sys_pct"], 4)
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = (json.dumps(run(), ensure_ascii=False, indent=2)+"\n").encode()
    target = HERE/"results.json"
    if args.check:
        if target.read_bytes() != result:
            raise SystemExit("result mismatch")
    else:
        target.write_bytes(result)
    print(hashlib.sha256(result).hexdigest()[:12])
