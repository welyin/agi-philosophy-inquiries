"""Reproduce the Morvan et al. measured momentum correlations without loading pickle code."""
import argparse
import hashlib
import json
import pickletools
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MD5 = "29a001b83654d577cabadf28bea549a9"
REFERENCE_INDICES = {
    "1": [0,9,21,29,38,50,58,69,79,90,0],
    "2": [0,21,41,61,81,0,21,40,61,80,0],
    "3": [0,30,60,9,23,43,75,11,40,74,0],
}


def read_public_bytes(path):
    blob = path.read_bytes()
    assert hashlib.md5(blob).hexdigest() == MD5
    # Only decode literal complex arrays and their public keys; execute no pickle operations.
    result = {}
    for op, item, _ in pickletools.genops(blob):
        if op.name == "SHORT_BINUNICODE" and item.startswith("n="):
            n = int(item[2:])
        if op.name == "SHORT_BINUNICODE" and item.startswith("flux="):
            flux = round(10*float(item[5:]))
        if op.name == "BINBYTES":
            result[n,flux] = np.frombuffer(item,dtype="<c16").reshape(-1,24)
    assert len(result)==55
    return result


def spectrum(sample, wrap_positive, window):
    planes = np.fft.fft2(sample-sample.mean(),norm="forward")
    def order(count,positive):
        value = -2*np.pi*np.arange(count)/count
        value = value%(2*np.pi) if positive else (value+np.pi)%(2*np.pi)-np.pi
        return np.argsort(value)
    planes = planes[order(len(sample),wrap_positive)][:,order(24,False)]
    intensity = abs(planes[window[0]:window[1]])**2
    return np.array([np.interp(np.linspace(0,23,100),np.arange(24),row) for row in intensity])


def indices(data):
    windows = [(10,30),(8,20),(18,28)]
    result = {}
    for n,window in enumerate(windows,1):
        ref = spectrum(data[n,0], n in (2,3),window)
        values=[]
        for f in range(11):
            current=spectrum(data[n,f],n in (2,3),window)
            values.append(int(np.argmax([np.sum(np.roll(current,i,axis=1)*ref) for i in range(100)])))
        result[str(n)] = values
    return result


def statistics(observed):
    # Reproduce the authors' 100 sample, inclusive [0,1] momentum convention.
    flux = np.arange(11)/10
    single = np.unwrap(2*np.pi*np.asarray(observed["1"])/99)/(2*np.pi)
    slope = np.dot(flux,single)/np.dot(flux,flux)
    out = {}
    for n in (2,3):
        measured = np.asarray(observed[str(n)])/99
        predicted = n*slope*flux
        residual = (measured-predicted+.5)%1-.5
        unit_charge = (measured-slope*flux+.5)%1-.5
        out[str(n)] = {"rms_mismatch_in_turns":round(float(np.sqrt(np.mean(residual[1:]**2))),8),
                       "rms_if_unit_charge_in_turns":round(float(np.sqrt(np.mean(unit_charge[1:]**2))),8),
                       "measured_at_fraction_point_two":round(float(measured[2]),8),
                       "predicted_at_fraction_point_two":round(float(predicted[2]%1),8),
                       "maximum_abs_mismatch_in_turns":round(float(max(abs(residual))),8)}
    return {"one_photon_slope_turns_per_control":round(float(slope),8),
            "public_correlation_peak_grid_indices":observed,"multi_photon_holdout":out}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,help="author's Copy of full_flux_dep.pickle")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    rows=indices(read_public_bytes(args.source)) if args.source else REFERENCE_INDICES
    if args.source and REFERENCE_INDICES:
        assert rows == REFERENCE_INDICES
    results = statistics(rows)
    if args.check:
        assert results==json.loads((HERE/"independent_results.json").read_text(encoding="utf-8"))
        print("3177 independent OK")
    else:
        print(json.dumps(results,indent=2))
