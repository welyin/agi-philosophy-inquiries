"""Audit Fe3Al(127) 66-degree spectra and an optical-phase ambiguity."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import struct
import zipfile
import zlib

import numpy as np


HERE = Path(__file__).resolve().parent
MEMBERS = ("Supplementary/FigS4a_100averages.csv","Supplementary/FigS4a_50000averages.csv")
HASHES = ("1a68195b9275e8715caf04442690e930cfbc57fdebe5024e6e4c9ec4a8d7367f",
          "4a79286c914b13bea8a9af4c9a7caadbfff46420ce8e090cb8e76a4fc824b43f")
# Rows: count, sum(x), sum(y), sum(x²), sum(y²), sum(xy).
# x: 100 averages, y: 50000 averages. Uniform comparison grid in mm/us.
STATS=np.array([[40,-18.034662816547,-18.344139888829,10.562826253362,9.982768967692,9.306095187537],
                [60,-67.039022282132,-49.947946938110,79.230629709149,42.940924752203,55.974627395746]])
PEAKS=np.array([[2.8768381,2.8640665],[5.4096918,4.8017779]])


def members(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            return [z.read(name) for name in MEMBERS]
    raw = path.read_bytes()
    i=0
    data=[]
    for name,size in zip(MEMBERS,(215106,111591)):
        hdr=struct.unpack_from("<4s5H3I2H",raw,i)
        assert hdr[0]==b"PK\x03\x04" and hdr[3]==8
        namelen,extralen=hdr[-2:]
        assert raw[i+30:i+30+namelen].decode()==name
        start=i+30+namelen+extralen
        d=zlib.decompress(raw[start:start+size],-15)
        end=start+size
        assert struct.unpack_from("<4sIII",raw,end)==(b"PK\x07\x08",zlib.crc32(d),size,len(d))
        data.append(d)
        i=end+16
    assert i==len(raw)
    return data


def verify_source(path):
    data=members(path)
    assert tuple(hashlib.sha256(d).hexdigest() for d in data)==HASHES
    curves=[np.loadtxt(io.BytesIO(d),delimiter=",",skiprows=1) for d in data]
    assert [a.shape for a in curves]==[(26047,2),(13080,2)]
    assert all(np.all(np.diff(a[:,0])>0) for a in curves)
    grid=2.025+.05*np.arange(100)
    x,y=[np.interp(grid,a[:,0],a[:,1]) for a in curves]
    for j,(left,right) in enumerate(((2,4),(4,7))):
        mask=(grid>=left)&(grid<right)
        a,b=x[mask],y[mask]
        np.testing.assert_allclose([len(a),sum(a),sum(b),a@a,b@b,a@b],STATS[j],rtol=0,atol=5e-11)
        for index,curve in enumerate(curves):
            band=curve[(curve[:,0]>=left)&(curve[:,0]<right)]
            assert band[band[:,1].argmax(),0]==PEAKS[j,index]


def calculate():
    n,x,y,xx,yy,xy=STATS[0]
    gain=(xy-x*y/n)/(xx-x*x/n)
    offset=(y-gain*x)/n
    rows=[]
    for j,(n,x,y,xx,yy,xy) in enumerate(STATS):
        sse=yy-2*gain*xy-2*offset*y+gain**2*xx+2*gain*offset*x+n*offset**2
        corr=(xy-x*y/n)/math.sqrt((xx-x*x/n)*(yy-y*y/n))
        rows.append({"velocity_band_mm_per_us":[2,4] if j==0 else [4,7],
                     "n_comparison_knots":int(n),"correlation":round(corr,9),
                     "rms_y_minus_calibrated_x":round(math.sqrt(sse/n),9),
                     "rms_y_about_band_mean":round(math.sqrt((yy-y*y/n)/n),9),
                     "original_two_strongest_peak_positions":PEAKS[j].tolist(),
                     "inter_average_peak_shift_absolute_MHz_at_10um":round(abs(PEAKS[j,1]-PEAKS[j,0])*100,8)})
    # First-order thin reflecting interface, matched symmetric probe rays.
    coeff=4*math.pi*math.sqrt(1-(.532/(2*10))**2)/532 # rad per nm
    angles=np.deg2rad([-3.,0.,3.,90.])
    def voltage(amplitude,intrinsic,displacement):
        return amplitude*np.sin(angles)+(intrinsic+coeff*displacement)*np.cos(angles)
    np.testing.assert_allclose(voltage(.002,0,.1),voltage(.002,.1*coeff,0),rtol=0,atol=1e-15)
    assert np.linalg.matrix_rank(np.stack([np.sin(angles),np.cos(angles),coeff*np.cos(angles)],axis=1))==2
    return {"round":2492,"source_sha256_in_100_then_50000_order":HASHES,
            "common_grid":"2.025+.05k mm/us, k=0,...,99","train_gain":round(gain,10),
            "train_offset":round(offset,10),"curve_comparison":rows,
            "two_kz_rad_per_nm_at_matched_probe_angle":round(coeff,12),
            "intrinsic_reflection_phase_mimicking_100pm_rad":round(.1*coeff,12),
            "phase_offset_3deg_and_amplitude_ratio_1e_minus3_apparent_pm":round(1000*.001*math.tan(math.radians(3))/coeff,8),
            "max_unresolved_imag_r_for_10pm_at_perfect_phase":round(.01*coeff,12)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--archive",type=Path)
    args=parser.parse_args()
    if args.archive:
        verify_source(args.archive)
    out=json.dumps(calculate(),indent=2)+"\n"
    target=HERE/"independent_results.json"
    if args.check:
        assert target.read_text(encoding="utf-8")==out
    else:
        target.write_text(out,encoding="utf-8")
    print("2492 independent",hashlib.sha256(out.encode()).hexdigest()[:12])
