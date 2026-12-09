"""Transport low-setting amplitudes to the observed high-setting timing distribution."""
import argparse
import hashlib
import json
import runpy
from collections import Counter
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGEST = "0d381f0520d5700ece811a53922850daccec87bf0e3aa18d56579437f9a0dd58"

def extract(path):
    import numpy as np
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("Unexpected calibration source")
    reader = runpy.run_path(str(HERE.parent/"3896"/"check.py"))["NumericReader"]
    with path.open("rb") as input_file:
        data=reader(input_file).load()
    certificates={}
    for axis,lo,hi in (("y",250.,300.),("z",300.,500.)):
        values=data["opt_filt_amps_1D_"+axis]
        amplitudes=np.asarray(values[lo])
        low_tags=values[str(lo)+"_offsets"]
        high_tags=values[str(hi)+"_offsets"]
        high_counts=Counter(high_tags)
        n_high=len(high_tags)
        weights=np.zeros(len(amplitudes))
        for tag in np.unique(low_tags):
            matches=low_tags==tag
            weights[matches]=high_counts[tag]/(n_high*matches.sum())
        missing=sum(n for k,n in high_counts.items() if k not in set(low_tags))/n_high
        order=np.argsort(amplitudes)
        cdf=np.cumsum(weights[order])
        cut_values=[float(amplitudes[order[np.searchsorted(cdf,t)]]) for t in (0.5-missing,0.5)]
        counts=[]
        for tag in sorted(set(low_tags)|set(high_tags)):
            amplitude=amplitudes[low_tags==tag]
            at_cuts=[[int(np.sum(amplitude<x)),int(np.sum(amplitude<=x))] for x in cut_values]
            counts.append([int(tag),len(amplitude),int(high_counts[tag]),*at_cuts])
        certificates[axis]={"levels":[lo,hi],"high_median":float(np.median(values[hi])),
                            "low_order_cut_values":cut_values,"offset_counts":counts}
    return {"source_sha256":DIGEST, "reader":"../3896/check.py",
            "source_url":"https://github.com/Moore-Lab/decay_analysis/tree/33d31f2f294605db90b155298c84909195d47fb7/data/20231017",
            "calibration":certificates}

def verify(data):
    output={}
    for axis,group in data["calibration"].items():
        counts=group["offset_counts"]
        n=sum(row[2] for row in counts)
        absent=sum(row[2] for row in counts if row[1]==0)
        fractions=[Fraction(1,2)-Fraction(absent,n),Fraction(1,2)]
        assert fractions[0]>0
        for j,target in enumerate(fractions):
            below=at=Fraction(0)
            for tag,low,high,*cuts in counts:
                if low:
                    left,right=cuts[j]
                    assert 0<=left<=right<=low
                    below+=Fraction(high*left,n*low)
                    at+=Fraction(high*right,n*low)
            assert below<target<=at,(axis,j,below,target,at)
        lo,hi=group["levels"]
        ratios=sorted(group["high_median"]*lo/(hi*v) for v in group["low_order_cut_values"])
        output[axis]={"high_windows":n,"windows_without_low_offset":absent,
                      "observed_over_predicted_median":[round(r,10) for r in ratios]}
    return output

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    inp=HERE/"timing_inputs.json"
    res=HERE/"timing_results.json"
    data=extract(args.source) if args.source else json.loads(inp.read_text(encoding="utf8"))
    value=verify(data)
    if args.check:
        assert data==json.loads(inp.read_text(encoding="utf8"))
        assert value==json.loads(res.read_text(encoding="utf8"))
        print("3897 timing-conditioned transport verified")
    else:
        if args.source:
            inp.write_text(json.dumps(data,separators=(",",":"))+"\n",encoding="utf8")
        res.write_text(json.dumps(value,indent=2)+"\n",encoding="utf8")
