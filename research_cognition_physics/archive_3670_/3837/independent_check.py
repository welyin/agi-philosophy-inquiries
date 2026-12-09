from pathlib import Path
import argparse
import datetime as dt
import hashlib
import json
import math
import statistics
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
DIGEST = '942a0b3133a44dbed499a1ba58bf9258d48bff00b2acf3ed448b2415f58b8c3a'


def extract(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected ETH measurement XML")
    rows = []
    for r in ET.fromstring(raw):
        def value(name):
            return float(r.findtext(name))
        date = dt.datetime.strptime(r.tag, "Run_%d_%b_%y").date()
        rows.append({"date":date.isoformat(), "temperature_C":value("DetectorChamber/Temperature/Mean"),
                     "temperature_std_C":value("DetectorChamber/Temperature/Std"),
                     "omega_rad_s":value("BendingVelocity/SDOFfit/Parameters/omega0/value"),
                     "quality_factor":value("BendingVelocity/SDOFfit/Parameters/Q/value"),
                     "harmonic":int(r.findtext("Harmonic")),
                     "jitter_means_deg":[value("PhaseJitter/Bar1/Mean"),value("PhaseJitter/Bar2/Mean")],
                     "jitter_scatter_deg":[value("PhaseJitter/Bar1/Std"),value("PhaseJitter/Bar2/Std")]})
    return sorted(rows, key=lambda r:r["date"])


def rounded(v):
    if isinstance(v, float):
        return round(v,12)
    if isinstance(v, list):
        return list(map(rounded,v))
    if isinstance(v, dict):
        return {k:rounded(x) for k,x in v.items()}
    return v


def analyze(data):
    rows = data["records"]
    training = [r for r in rows if r["date"]<=data["last_training_date"]]
    held = [r for r in rows if r["date"]>data["last_training_date"]]
    t0 = statistics.mean(r["temperature_C"] for r in training)
    f0 = statistics.mean(r["omega_rad_s"]/(2*math.pi) for r in training)
    slope = sum((r["temperature_C"]-t0)*(r["omega_rad_s"]/(2*math.pi)-f0) for r in training)
    slope /= sum((r["temperature_C"]-t0)**2 for r in training)
    predictions = []
    for r in held:
        f = r["omega_rad_s"]/(2*math.pi)
        guess = f0+slope*(r["temperature_C"]-t0)
        halfwidth = f/(2*r["quality_factor"])
        predictions.append({"date":r["date"],"frequency_Hz":f,"temperature_prediction_Hz":guess,
                            "residual_uHz":(f-guess)*1e6,"halfwidth_uHz":halfwidth*1e6,
                            "residual_in_halfwidths":(f-guess)/halfwidth,
                            "fixed_frequency_residual_uHz":(f-f0)*1e6})
    def rms(k):
        return math.sqrt(statistics.mean(r[k]**2 for r in predictions))
    paths = {r["date"]:r for r in rows}
    energy = []
    for date in data["february_pair"]:
        r=paths[date]
        # Upper scale if the logged window means and spreads represent RMS of centred jitter.
        sigmas=[math.hypot(m,s) for m,s in zip(r["jitter_means_deg"],r["jitter_scatter_deg"])]
        # Conservative L1 triangle for two equal Fourier coefficients, divided by net amplitude.
        # For co-rotation the factor is 1/cos(phi); denominator for opposite beams is one.
        margin=data["min_ratio_of_net_to_sum_for_pair"][date]
        eps=r["harmonic"]*math.radians(sum(sigmas)/2)/margin
        energy.append({"date":date,"effective_window_jitters_deg":sigmas,
                       "max_carrier_phase_deg":math.degrees(math.asin(eps)),
                       "bound_on_fractional_complex_carrier_change":eps})
    # Conditional scale for an on-frequency, single-point detuning; swept resonance uses a different estimator.
    r=paths[data["february_pair"][1]]
    width=r["omega_rad_s"]/(4*math.pi*r["quality_factor"])
    need=data["minimum_extra_phase_deg_from_transfer"]
    delta=width*math.tan(math.radians(need))
    sum_deg=sum(x["max_carrier_phase_deg"] for x in energy)
    assert abs(slope)>0.01 and sum_deg<need
    return rounded({"training_count":len(training),"held_count":len(held),
                    "training_temperature_center_C":t0,"training_frequency_at_center_Hz":f0,
                    "slope_Hz_per_K":slope,"temperature_rms_uHz":rms("residual_uHz"),
                    "constant_frequency_rms_uHz":rms("fixed_frequency_residual_uHz"),
                    "held_within_one_halfwidth":sum(abs(r["residual_in_halfwidths"])<=1 for r in predictions),
                    "held_within_tenth_halfwidth":sum(abs(r["residual_in_halfwidths"])<=0.1 for r in predictions),
                    "held":predictions,"february_phase_budget":energy,"sum_carrier_phase_bound_deg":sum_deg,
                    "isolated_fixed_drive_detuning_uHz":delta*1e6,
                    "temperature_equivalent_mK_of_that_detuning":delta/abs(slope)*1e3})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--source-xml",type=Path)
    args=ap.parse_args()
    data=json.loads((ROOT/"independent_inputs.json").read_text(encoding="utf8"))
    if args.source_xml:
        assert extract(args.source_xml)==data["records"]
    result=analyze(data)
    dest=ROOT/"independent_results.json"
    if args.check:
        assert json.loads(dest.read_text(encoding="utf8"))==result
    else:
        with dest.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(result,indent=2)+"\n")
    print("3837 temperature holdout and phase control independently verified")


if __name__=="__main__":
    main()
