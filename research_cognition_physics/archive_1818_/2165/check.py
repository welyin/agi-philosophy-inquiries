"""Reanalyse the selected sphere impulses. Re-run with --check."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def count_rows(rows, charge_cut, impulse_cut):
    low = [abs(p) for q, p in rows if q < charge_cut]
    high = [abs(p) for q, p in rows if q >= charge_cut]
    return {
        "low": [sum(x > impulse_cut for x in low), len(low)],
        "high": [sum(x > impulse_cut for x in high), len(high)],
    }


def random_label_probability(table):
    # Conditional on the row and column margins and every outlier being high.
    lo, nlo = table["low"]
    hi, nhi = table["high"]
    assert lo == 0
    return math.comb(nhi, hi) / math.comb(nlo+nhi, hi)


def calc(d):
    old, new, choice = d["published_2024"], d["published_2026"], d["analysis_choices"]
    units = d["physical_constants"]
    m_alpha = units["alpha_rest_MeV"]
    momenta = [math.sqrt(t*(t+2*m_alpha)) for t in new["alpha_line_MeV"]]
    gain = old["gain_fraction_x"]
    sigma = max(old["best_and_worst_sigma_x_MeV_over_c"])
    step = choice["round_threshold_up_MeV_over_c"]
    pre_cut = (1+gain)*momenta[-1] + choice["nominal_companion_scale_MeV_over_c"]
    threshold = step * math.ceil((pre_cut + choice["noise_widths_for_threshold"]*sigma)/step)
    cutq = choice["large_charge_e"]
    blocks = [rows for _, _, rows in d["days"]]
    pooled = [row for block in blocks for row in block]
    by_day = {day: count_rows(rows, cutq, threshold) for day, _, rows in d["days"]}
    summary = count_rows(pooled, cutq, threshold)
    assert sorted(len(x) for x in blocks) == [11,12,22,38]
    assert summary == {"low":[0,68], "high":[8,15]}
    assert list(by_day.values())[-1] == {"low":[0,16], "high":[1,6]}
    assert 380 == threshold

    # Straight paths from the centre of the trap to the square detector, normal along x.
    dist, uncertainty = new["distance_mm"]
    closest = dist - uncertainty
    half_face = new["half_face_mm"]
    min_cos = closest / math.sqrt(closest**2 + 2*half_face**2)
    B = choice["prospective_extra_signed_error_bound_MeV_over_c"]
    k = old["max_alpha_momentum_loss_MeV_over_c_simulation"]
    prospective = {}
    for t, p in zip(new["alpha_line_MeV"], momenta):
        margin = (1-gain)*(p-k)*min_cos-B
        err = sigma**2/(sigma**2+margin**2)
        assert margin > 0
        momentum_SI = p*1e6*units["joule_per_eV"]/units["c_m_s"]
        mass = old["nominal_mass_pg"]*1e-15
        prospective[str(t)] = {
            "p_MeV_over_c": p, "SI_impulse_kg_m_per_s": momentum_SI,
            "quadratic_recoil_energy_from_rest_eV_at_nominal_mass":
                momentum_SI**2/(2*mass*units["joule_per_eV"]),
            "projected_sign_margin_MeV_over_c": margin,
            "wrong_sign_upper_good_events": err,
            "right_sign_lower_if_declared_impurity":
                (1-choice["prospective_impure_fraction"])*(1-err),
            "impurity_strictly_below_to_beat_one_half": 1-0.5/(1-err),
        }
    return {
        "raw_inputs_count":len(pooled), "count_divided_by_all_charge_steps":len(pooled)/old["charge_events"],
        "recoil_threshold_MeV_over_c":threshold,
        "groups_exceeding_and_number_in_group":summary,
        "groups_by_dataset":by_day,
        "groups_before_last_dataset": count_rows([r for block in blocks[:-1] for r in block],cutq,threshold),
        "largest_low_charge_absolute_recoil":max(abs(p) for q,p in pooled if q<cutq),
        "largest_high_charge_absolute_recoil":max(abs(p) for q,p in pooled if q>=cutq),
        "exact_probability_given_margins_if_labels_exchangeable_within_independent_blocks":
            math.prod(random_label_probability(t) for t in by_day.values()),
        "positive_tail_fraction_2024_gt60":old["above_60_e"]/old["charge_events"],
        "positive_tail_fraction_2026_gt50":new["above_50_e"]/new["charge_events"],
        "new_two_face_test":{
            "min_cos_face":min_cos,
            "predicted_clean_same_angle_ratio_Po_over_Bi":momenta[1]/momenta[0],
            "line_specific":prospective,
        }
    }


def quantize(x):
    if isinstance(x,float):
        return float(format(x,".12g"))
    if isinstance(x,dict):
        return {k:quantize(v) for k,v in x.items()}
    return x


def verify_originals(data_root, inputs):
    """Optional local re-extraction; accept only the recorded original SHA256."""
    import io
    import pickle
    import numpy as np
    from numpy import _core

    class NumericDataOnly(pickle.Unpickler):
        def find_class(self, module, name):
            allowed = {("numpy","ndarray"):np.ndarray, ("numpy","dtype"):np.dtype}
            for base in ("numpy.core","numpy._core"):
                allowed[(base+".multiarray","_reconstruct")] = _core.multiarray._reconstruct
                allowed[(base+".multiarray","scalar")] = _core.multiarray.scalar
                allowed[(base+".numeric","_frombuffer")] = _core.numeric._frombuffer
            if (module,name) not in allowed:
                raise ValueError("Unexpected pickle global",module,name)
            return allowed[(module,name)]

    for day, expected_hash, expected_rows in inputs["days"]:
        content = (data_root/day/f"pulse_recon_no_sub_refined_{day}.pkl").read_bytes()
        if hashlib.sha256(content).hexdigest() != expected_hash:
            raise ValueError("Dataset hash mismatch",day)
        records = NumericDataOnly(io.BytesIO(content)).load()
        extracted = [[int(np.rint(r["charge_after"]-r["charge_before"])),
                      round(0.708*float(r["refined_x_amp_sub"]),6)] for r in records.values()]
        if extracted != expected_rows:
            raise ValueError("Dataset rows differ",day)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--data-root", type=Path, help="Optional data/ directory from the pinned author commit")
    args = cli.parse_args()
    inp = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    if args.data_root is not None:
        verify_originals(args.data_root,inp)
    s = json.dumps(quantize(calc(inp)), ensure_ascii=False, indent=2) + "\n"
    path = HERE/"results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != s:
            raise SystemExit("Stored results differ")
    else:
        with path.open("w",encoding="utf-8",newline="\n") as f:
            f.write(s)
    print("2165 main PASS", hashlib.sha256(s.encode()).hexdigest()[:12])
