"""Recheck antidot periods with NumPy and the Python standard library."""
import argparse
import hashlib
import json
import re
import zipfile
import xml.etree.ElementTree as ET
import struct
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INPUTS = HERE / 'experiment_inputs.json'
RESULTS = HERE / 'experiment_results.json'


def mat_element(block, start):
    word, count = struct.unpack_from('<II', block, start)
    if word >> 16:
        return word & 65535, block[start + 4:start + 4 + (word >> 16)], start + 8
    return word, block[start + 8:start + 8 + count], start + 8 + (count + 7) // 8 * 8


def load_vectors(path, wanted):
    """Read only named numeric arrays of the deposited little-endian MAT v5 files."""
    data = path.read_bytes()
    assert data[:10] == b'MATLAB 5.0' and data[126:128] == b'IM'
    kind = {1:'i1', 2:'u1', 3:'<i2', 4:'<u2', 5:'<i4', 6:'<u4', 7:'<f4', 9:'<f8'}
    found = {}
    pos = 128
    while pos < len(data):
        tag, count = struct.unpack_from('<II', data, pos)
        assert tag == 15
        block = zlib.decompress(data[pos + 8:pos + 8 + count])
        pos += 8 + count
        _, _, off = mat_element(block, 8)  # array flags
        _, _, off = mat_element(block, off)  # dims; source vectors only
        _, name, off = mat_element(block, off)
        name = name.decode('ascii')
        if name in wanted:
            t, vect, _ = mat_element(block, off)
            found[name] = np.frombuffer(vect, dtype=kind[t]).astype(float)
    assert set(found) == set(wanted)
    return found


def spectrum(gate, traces):
    """Hann periodogram per field row; retain local maxima and their relative scores."""
    n = len(gate)
    dx = abs(gate[1] - gate[0])
    x = np.linspace(-1, 1, n)
    basis = np.column_stack([x**k for k in range(3)])
    centered = traces - (basis @ np.linalg.lstsq(basis, traces.T, rcond=None)[0]).T
    traces = centered * np.hanning(n)
    spectra = abs(np.fft.rfft(traces, n=32 * n, axis=1))**2
    frequency = np.fft.rfftfreq(32 * n, dx)
    mask = (frequency * n * dx >= 2) & (frequency * n * dx <= min(20, (n-1)/2))
    selected = []
    for batch in [spectra, *np.array_split(spectra, 3)]:
        power = batch.mean(axis=0)
        i = np.flatnonzero(mask & (power > np.roll(power, 1)) & (power > np.roll(power, -1)))
        if len(i):
            i = i[np.argsort(-power[i])][:3]
        dominant = np.flatnonzero(mask)[np.argmax(power[mask])]
        selected.append({'max_including_edges_mV':round(1/frequency[dominant], 5),
                         'interior_peaks_mV_rel_power':[[round(1/frequency[j], 5),
                          round(power[j]/power[dominant], 5)] for j in i]})
    return selected


def raw_data(folder, source):
    vectors = load_vectors(folder/source, {'V1_Range','V1_Step','B_Range','B_Step','R2', 'B_set'})
    v0, v1 = vectors['V1_Range']
    dv = vectors['V1_Step'].item()
    n = round(abs((v1-v0)/dv))+1
    nobs = len(vectors['R2'])
    nb = nobs//n
    gate = (v0 + np.arange(n) * dv)*1000
    fields = vectors['B_set'][:nb*n].reshape(nb,n)[:,0]
    data = 1/vectors['R2'][:nb*n].reshape(nb,n)
    assert np.isfinite(data).all()
    b0 = vectors['B_Range'][0]
    b1 = b0 + (nb-1)*vectors['B_Step'].item()
    return {'rows':nb, 'gate_samples':n, 'partial_excluded':nobs% n,
            'nominal_B_T':[round(float(v),5) for v in [b0,b1]],
            'B_set_first_sample_first_last_row_as_stored':[round(float(v),5) for v in [fields[0],fields[-1]]],
            'scan_gate_V':[round(float(v),6) for v in [v0,v1]],
            'period_mV_and_power_full_low_mid_high':spectrum(gate, data)}


def calculate(src):
    p = src['published']
    vi, ei = p['2']['period_mV'],p['2']['width_mV']
    def divide(x,sx,y,sy):
        return {'center':x/y,'one_width_box':[max(x-sx,0)/(y+sy),(x+sx)/(y-sy)]}
    ratios = {k:divide(v['period_mV'],v['width_mV'],vi,ei) for k,v in p.items() if k!='2'}
    a, b = p['2/3'],p['4/3']
    r = divide(a['period_mV'],a['width_mV'],b['period_mV'],b['width_mV'])
    return {'integer_normalized_gate_periods':ratios,
            'two_fractional_periods_ratio':r,
            'same_charge_capacitance_ratio_C43_over_C23':r,
            'integer_predictions_mV':[vi/3,vi*2/3],
            'equal_C_equal_charge_disjoint_widths':a['period_mV']-a['width_mV']>b['period_mV']+b['width_mV'],
            'raw_summary':src['raw_summary']}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--source-dir',type=Path)
    args=ap.parse_args()
    src=json.loads(INPUTS.read_text(encoding='utf-8'))
    if args.source_dir:
        for name,digest in src['md5'].items():
            assert hashlib.md5((args.source_dir/name).read_bytes()).hexdigest()==digest, name
        with zipfile.ZipFile(args.source_dir/'Analysis_Periods_Fig4_Fig5.mlx') as archive:
            document = ' '.join(ET.fromstring(archive.read('matlab/document.xml')).itertext())
        for var, key in [('dV','period_mV'),('err_dV','width_mV')]:
            array = re.search(r'(?m)^'+var+r'\s*=\s*\[([^\]]+)\]', document)
            values = [float(v) for v in array[1].split()]
            assert all(values[index] == src['published'][ff][key]
                       for index,ff in [(1,'2/3'),(3,'4/3'),(5,'2')])
        for name,summary in src['raw_summary'].items():
            assert raw_data(args.source_dir,name)==summary, name
    result=calculate(src)
    if args.check:
        assert json.loads(RESULTS.read_text(encoding='utf-8'))==result
        print('PASS: deposited-period ratios and five field-resolved scan summaries')
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()