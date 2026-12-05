"""Check a cross-specimen heat budget from published melting powers without assuming k(T)."""

import argparse
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path


FIGS = {
    210: ("9b5e8da1d65f6434ba724b75e635eb6427a4a0802c05e15278e1ccb43b01d8e4",
          2170, [(313960,15567),(332455,15387),(378265,15518),(423846,14917)]),
    500: ("a3e819a9fa810a0aabff1d722315b13ba05502fd9e3b3f7a0aaca25a4398959a",
          3400, [(312176,24579),(339683,23205),(402651,23828),(465554,22759)]),
}
OPTICAL = {
    "210": [154,0.609334635,0.620568959,0.615196732],
    "500": [848,0.562236779,0.591325659,0.573453347],
}


def check_optical_files(folder):
    """Frozen, hash-guarded HDF5 paths in the accompanying report. No HDF5 dependency."""
    for length, (digest, count, chunks) in FIGS.items():
        filename = "Fig8_C%d.fig" % length
        path = folder / filename
        if not path.exists():
            path = folder / ("2498_"+filename)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("different author FIG version: "+filename)
        # Compact HDF5 doubles: Mc and Ae (C210); Tc and Le (C500).
        labels = [(744142,22.1),(1329866,22.0)] if length == 210 else [
            (794529,10.34349),(1369465,10.34349)]
        for address, label in labels:
            assert all(abs(v-label) < 1e-12 for v in struct.unpack_from("<dd",raw,address))
        if length == 500:
            # /#refs#/Dc/XData is the physical n=1 trace, unlike the vertical line.
            x1 = struct.unpack("<1763d",zlib.decompress(raw[655753:655753+12526]))
            assert abs(max(x1)-10.01797991621513) < 1e-12
        incident, reflected, transmitted, absorption = (
            struct.unpack("<%dd"%count, zlib.decompress(raw[start:start+size]))
            for start, size in chunks
        )
        selected = []
        for x, r, t, a in zip(incident,reflected,transmitted,absorption):
            if 10 <= x <= 16 and all(math.isfinite(v) for v in (r,t,a)):
                assert abs(a-(1-r-t)) < 2e-14
                selected.append(a)
        observed = [len(selected), *[round(v,9) for v in
                    (min(selected),max(selected),math.fsum(selected)/len(selected))]]
        if observed != OPTICAL[str(length)]:
            raise ValueError("optical trace differs: "+filename)


def evaluate():
    # Pottier et al., Journal of Applied Physics 129, 184503, figure 8 and section IV.B.
    ps, pl = 22.0, 10.3  # mW, the two separately measured endpoint damage levels
    ls, ll, ell = 210.0, 500.0, 9.0  # micrometres
    pred = ps*(ls+ell)/(ll+ell)
    ratio = pl/pred
    no_leak_length = (pl*ll-ps*ls)/(ps-pl)
    assert math.isclose(ps*(ls+no_leak_length), pl*(ll+no_leak_length))

    def lower_leak(max_long_deficit=0, intrinsic_ratio=1.0, cal=0.0):
        numerator = (pl*(1-cal)*(ll+ell-max_long_deficit)
                     - intrinsic_ratio*ps*(1+cal)*(ls+ell))
        return max(0.0, numerator/(ll+ell))

    # Exact attainability for the point-source case: the short beam has no loss.
    # In the long one, put all the required loss at the tip / at an interior sink.
    moment = pl*(ll+ell)-ps*(ls+ell)
    sinks = {str(x): moment/(x+ell) for x in (ll/2, ll)}
    for pos, loss in sinks.items():
        assert 0 < loss < pl
        assert math.isclose(ps*(ls+ell), pl*(ll+ell)-(ell+float(pos))*loss)
    calibration = (ratio-1)/(ratio+1)
    assert lower_leak(cal=calibration) < 1e-12
    deficit = (pl*(ll+ell)-ps*(ls+ell))/pl
    assert lower_leak(max_long_deficit=deficit) < 1e-12
    return {
        "source": "Pottier et al., arXiv:2012.00421v2, section IV and Fig. 8",
        "source_fig_sha256":{str(beam):value[0] for beam,value in FIGS.items()},
        "optical_incident_10_to_16_mW_count_min_max_mean_absorptance":OPTICAL,
        "archived_vertical_markers_mW_C210_subpanels_and_C500":[22,22.1,10.34349],
        "archived_C500_mode1_trace_max_mW":10.01797991621513,
        "lower_mW_if_using_frequency_plot_markers":10.34349-22.1*(ls+ell)/(ll+ell),
        "printed_tip_damage_absorbed_power_mW": [ps,pl],
        "beam_lengths_um": [ls,ll], "common_effective_clamp_length_um": ell,
        "no_loss_long_prediction_mW_from_short": pred,
        "long_over_short_kirchhoff_scale_required_without_losses": ratio,
        "long_nonbase_power_lower_bound_mW_central_model": lower_leak(),
        "lower_fraction_of_long_input": lower_leak()/pl,
        "no_loss_fit_equal_clamp_length_um": no_leak_length,
        "nonbase_power_needed_mW_by_long_sink_position_um": sinks,
        "long_lower_mW_if_long_spot_and_hotpoint_within_10_um_of_tip": lower_leak(10),
        "long_lower_mW_if_long_intrinsic_scale_up_to_1.05_short": lower_leak(intrinsic_ratio=1.05),
        "opposing_per_specimen_relative_power_bias_zero_bound": calibration,
        "long_effective_distance_deficit_um_zero_bound": deficit,
        "joint_lower_mW_10_um_1pct_calibration_and_1.05_intrinsic_ratio":
            lower_leak(10, 1.05, 0.01),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source-dir",type=Path,
                        help="directory containing the two unmodified author Fig8_C*.fig files")
    opts = parser.parse_args()
    if opts.source_dir:
        check_optical_files(opts.source_dir)
    decimal = {k: round(v, 12) if isinstance(v, float) else v for k, v in evaluate().items()}
    report = json.dumps(decimal, indent=2, ensure_ascii=False, sort_keys=True)+"\n"
    path = Path(__file__).with_name("independent_results.json")
    if opts.check:
        if path.read_text(encoding="utf-8") != report:
            raise SystemExit("2498 independent result mismatch")
    else:
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(report)
    print("2498 independent", hashlib.sha256(report.encode("utf-8")).hexdigest()[:12])
