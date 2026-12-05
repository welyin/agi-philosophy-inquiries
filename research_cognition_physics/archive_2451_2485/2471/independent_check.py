"""Time-only, background-orthogonal contrasts using the 2020 CENNS-10 Analysis A release."""
import argparse
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np


DATA = {
    "datanobkgsub.txt": ("4346ec521e91a7227b2e34ff8f3c269b", [351,799,387,328,319,324,320,300,332,292]),
    "bkgpdf.txt": ("ccc2df245a004a644cd04317d07b35df", [315.200016]*10),
    "cevnspdf.txt": ("5601234e03bc9bbd01066591629e72c0", [11.0840186561965,39.786368074107,18.701828313896,14.848422624734,11.8670251485304,9.4864221336829,7.5846044390403,6.0317460772211,4.7879727528062,3.8215970464973]),
    "brnpdf.txt": ("7ccf0fdc0d0010d2c6570d620816e4df", [56.18715005,328.8550544,111.95778862]+[0]*7),
    "delbrnpdf.txt": ("5d57e91a773f03368d149dc5739b6a01", [0,0,0,33.00001642]+[0]*6),
    "brnpdf+1sigBRNTimingMean.txt": ("edf00a561d1f934d3e8bef2c401e8d91",[29.78104324,309.9550071,183.9352723]+[0]*7),
    "brnpdf-1sigBRNTimingMean.txt": ("937c7c0f53aff94600ed7dfffb69de8b",[101.17057020,330.2173711,65.61229173]+[0]*7),
    "brnpdfBRNTimingWidthSyst.txt": ("5050ef987d122fae43eeef27b86ec1b2",[13.38929952,425.7303219,57.88032170]+[0]*7),
    "cevnspdfCEvNSTimingMeanSyst.txt": ("24455c1cd2acf4f359cf0942deb7b29b",[.67314350637333,40.174955339184,22.477753674874,16.433923146208,13.135737315883,10.4731052621456,8.3922459818259,6.700974921867,5.3051905864048,4.2329655595632]),
}


def verify_original(path):
    with zipfile.ZipFile(path) as archive:
        for name, (md5, projection) in DATA.items():
            match, = [p for p in archive.namelist() if p.endswith("/"+name) and "__MACOSX" not in p]
            contents = archive.read(match)
            assert hashlib.md5(contents).hexdigest() == md5
            bins = dict()
            rows = set()
            for line in contents.decode().splitlines():
                energy, f90, time, value = map(Decimal,line.split())
                rows.add((energy,f90,time))
                bins[time] = bins.get(time,Decimal(0))+value
            assert len(rows)==960 and sorted(bins)==[Decimal(".15")+Decimal(".5")*i for i in range(10)]
            assert [float(bins[t]) for t in sorted(bins)]==projection


def profile_contrast(signal, nuisance, counts, variance, shift):
    # Columns span the registered changes in the means. Gaussian weights are
    # fixed by nominal counts before looking at the observed sample.
    standard = np.sqrt(variance)
    design = np.column_stack(nuisance)/standard[:,None]
    target = signal/standard
    residual = target-design@np.linalg.lstsq(design,target,rcond=None)[0]
    information = residual@residual
    w = residual/standard/information
    np.testing.assert_allclose(w@np.column_stack(nuisance),0,atol=1e-9)
    np.testing.assert_allclose(w@signal,1,atol=1e-10)
    def rounded(v):
        return round(float(v),9) or 0.0
    return {
        "background_span_rank":int(np.linalg.matrix_rank(design)),
        "weights_per_observed_event":[rounded(x) for x in w],
        "information_at_published_central_templates":rounded(information),
        "estimated_multiplier_of_central_CEvNS_total":rounded(w@counts),
        "Poisson_standard_error_at_central_expectation":rounded(1/np.sqrt(information)),
        "empirical_Poisson_standard_error":rounded(np.sqrt((w*w)@counts)),
        "response_if_signal_is_published_shifted_time_template":rounded(w@shift)
    }


def run():
    vector = {name:np.array(values,dtype=float) for name, (_,values) in DATA.items()}
    counts = vector["datanobkgsub.txt"]
    signal = vector["cevnspdf.txt"]
    steady = vector["bkgpdf.txt"]
    prompt = vector["brnpdf.txt"]
    delayed = vector["delbrnpdf.txt"]
    assert sum(counts)==3752
    variance = signal+steady+prompt+delayed
    nuisance = [np.ones(10),prompt,delayed]
    shift = vector["cevnspdfCEvNSTimingMeanSyst.txt"]
    central = profile_contrast(signal,nuisance,counts,variance,shift)
    uncertain = nuisance+[vector["brnpdf+1sigBRNTimingMean.txt"],vector["brnpdf-1sigBRNTimingMean.txt"]]
    robust = profile_contrast(signal,uncertain,counts,variance,shift)
    w = np.array(robust["weights_per_observed_event"])
    assert robust["background_span_rank"]==5 and not np.any(w[:4])
    assert abs(w@vector["brnpdfBRNTimingWidthSyst.txt"])<1e-9
    first, last = int(sum(counts[4:7])), int(sum(counts[7:]))
    total = first+last
    tail = sum(math.comb(total,i) for i in range(first,total+1))/(2**total)
    def rnd(v):
        return round(float(v),9)
    return {"round":2471,"release":"10.5281/zenodo.3903810 Analysis A",
            "time_bin_centers_us":[.15+i/2 for i in range(10)],
            "released_on_counts":list(map(int,counts)),"base_shapes":central,
            "all_first_three_prompt_bins_free":robust,
            "robust_information_over_base":rnd(robust["information_at_published_central_templates"]/central["information_at_published_central_templates"]),
            "last_six_bins_equal_live_windows":{"first_three":first,"last_three":last,
            "difference":first-last,"difference_expected_for_signal_CV":rnd(sum(signal[4:7])-sum(signal[7:])),
            "empirical_independent_Poisson_SD":rnd(math.sqrt(total)),
            "conditional_flat_rate_two_sided_binomial_tail":rnd(2*tail)}}


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--zip",type=Path)
    cli.add_argument("--check",action="store_true")
    args = cli.parse_args()
    if args.zip:
        verify_original(args.zip)
    result = run()
    raw = (json.dumps(result, indent=2)+"\n").encode()
    out = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert result==json.loads(out.read_text(encoding="utf-8"))
    else:
        out.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
