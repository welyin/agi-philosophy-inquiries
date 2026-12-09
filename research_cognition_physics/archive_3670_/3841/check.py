from pathlib import Path
import argparse
import hashlib
import itertools
import json
import math
import tarfile

HERE = Path(__file__).resolve().parent


def harmonic(d, a, n):
    delta = math.sqrt((d - a) * (d + a))
    q = -a / (d + delta)
    return 2 * q**n * (d + n * delta) / delta**3


def susceptibility(n, inp):
    w = 2 * math.pi * n * inp["drive_mHz"] * 1e-3
    w0 = 2 * math.pi * inp["mode_mHz"] * 1e-3
    mass = inp["effective_mass_mg"] * 1e-6
    return 1 / (mass * (w0**2 - w**2 - 1j*w*w0/inp["Q"]))


def omit_trace(total, sigma, held, held_sigma):
    w = (sigma / held_sigma)**2
    others = (total - w*held) / (1-w)
    others_sigma = sigma / math.sqrt(1-w)
    pull = (held-others) / math.hypot(held_sigma, others_sigma)
    return [others, others_sigma, pull]


def calc(i):
    d, a = i["d0_mm"] * .001, i["dm_mm"] * .001
    h = [harmonic(d,a,n) for n in (1,2,3)]
    chi = [susceptibility(n,i) for n in (1,2,3)]
    force_ratio = h[1]/h[0]
    readout_ratio = abs(force_ratio * chi[1]/chi[0])
    others, sigma, pull = omit_trace(i["full_fit"],i["full_stat"],i["one_trace_fit"],i["one_trace_stat"])
    uncertainty_corners = []
    for sign in itertools.product([-1,1],repeat=4):
        inputs = [i[k] + s*i["rounding_half_last_digit"] for k,s in zip(
            ["full_fit","full_stat","one_trace_fit","one_trace_stat"],sign)]
        uncertainty_corners.append(omit_trace(*inputs))
    source_mu = others * i["G_unit_SI"] * i["source_mass_mg"] * 1e-6
    acceleration = [source_mu * c for c in h]
    force = [ac * i["target_mass_mg"]*1e-6 for ac in acceleration]
    # A quadratic in distance can match both reference harmonics,
    # but its fundamental then scales exactly linearly with stroke.
    e2 = (a/d)**2
    def derivative(s):
        return 1 - (1-e2)**1.5 * (1+2*e2*s*s) / (1-e2*s*s)**2.5
    low, high = 0., 1.
    for _ in range(60):
        mid = .5 * (low + high)
        if derivative(mid) > 0:
            low = mid
        else:
            high = mid
    stroke_ratio = (low + high) / 2
    def gap(s):
        return abs(s - harmonic(d,s*a,1)/h[0])
    assert gap(stroke_ratio) >= max(gap(j/500) for j in range(501))-1e-12
    numer = []
    for n in (1,2,3):
        dots = []
        for k in range(1024):
            theta = 2*math.pi*k/1024
            dots.append(math.cos(n*theta)/(d+a*math.cos(theta))**2)
        numer.append(2*math.fsum(dots)/len(dots))
    assert all(math.isclose(x,y,rel_tol=1e-12) for x,y in zip(h,numer))
    # Sensitivity to moving either measured endpoint, keeping the other fixed
    # or moving it independently. This is a design box, not a fit uncertainty.
    responses = []
    for lo,hi in itertools.product([-1,1],repeat=2):
        gaplo = d-a+lo*i["video_position_accuracy_mm"]*.001
        gaphi = d+a+hi*i["video_position_accuracy_mm"]*.001
        dc,am = (gaphi+gaplo)/2,(gaphi-gaplo)/2
        responses.append(abs(harmonic(dc,am,2)/harmonic(dc,am,1)))
    return {
        "held_trace_reconstruction_conditional":{"training_G_in_paper_units":others,"training_stat":sigma,
            "held_stat_pull":pull,"training_weight_fraction":1-(i["full_stat"]/i["one_trace_stat"])**2,
            "ranges_allowing_roundoff":[[min(col),max(col)] for col in zip(*uncertainty_corners)]},
        "gravity_model":{"acceleration_n1_n2_n3_m_s2":acceleration,"force_n1_n2_n3_fN":[f*1e15 for f in force],
            "displacement_n1_n2_n3_peak_nm":[abs(x*f)*1e9 for x,f in zip(chi,force)],
            "signed_F2_over_F1":force_ratio,"signed_F3_over_F1":h[2]/h[0],
            "magnitude_x2_over_x1":readout_ratio,"abs_chi2_over_chi1":abs(chi[1]/chi[0]),
            "source_lag_deg_at_f":360*i["drive_mHz"]*.001*i["source_delay_s"],
            "F_ratio_abs_nearby_geometry_design_range":[min(responses),max(responses)]},
        "linear_static_path":{"source_2f_over_f_upper":i["source_2f_over_f_upper"],
            "extra_2f_transfer_ratio_needed":abs(force_ratio)/i["source_2f_over_f_upper"]},
        "matched_quadratic_alternative":{"best_reduced_stroke_fraction":stroke_ratio,
            "best_stroke_mm":i["dm_mm"]*stroke_ratio,
            "fundamental_delta_over_full_fundamental":gap(stroke_ratio),
            "best_delta_acc_m_s2":abs(acceleration[0])*gap(stroke_ratio),
            "best_delta_readout_nm":abs(chi[0]*force[0])*gap(stroke_ratio)*1e9,
            "full_stroke_3f_delta_readout_nm":abs(chi[2]*force[2])*1e9,
            "half_stroke_fundamental_ratio_newton":harmonic(d,.5*a,1)/h[0],
            "half_stroke_fundamental_ratio_quadratic":.5}}


def verify_source(path, i):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == i["source_sha256"]
    with tarfile.open(path) as ar:
        result = ar.extractfile("2_results.tex").read().decode()
        methods = ar.extractfile("Supplementary.tex").read().decode()
        for token in ("5.89","0.20","6.04","0.06","approx1.6","approx 4.2"):
            assert token in result
        for token in ("183.8","3.59","4.9","0.3\\,\\%","inverse variance weights","509"):
            assert token in methods
        assert not any(n.endswith((".csv",".npy",".h5",".xlsx",".mat",".tsv")) for n in ar.getnames())


def stable(v):
    if isinstance(v,dict):
        return {k:stable(x) for k,x in v.items()}
    if isinstance(v,list):
        return [stable(x) for x in v]
    return float(f"{v:.10g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-tar",type=Path)
    args = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    if args.source_tar:
        verify_source(args.source_tar,inputs)
    results = stable(calc(inputs))
    dest = HERE / "results.json"
    if args.check:
        assert results == json.loads(dest.read_text(encoding="utf8"))
        print("3841 Vienna finite-stroke and split-trace checks passed")
    else:
        dest.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
