"""Independent time-domain refit of two published lithium DITRIS number traces."""
import io
import json
import math
from pathlib import Path
import sys

import numpy as np


# Yudkin et al. DOI 10.1038/s41467-024-46353-1, Source Data, Sheet1.
# Columns E:G, AC:AE. ms converted to microseconds; ordinate/error to 9 decimals.
TABLES = {
    265: """10 1.003436935 0.028698698
 12 0.967237896 0.016579589
 14 0.959438515 0.016328579
 16 0.954321771 0.018599390
 18 1.052636982 0.030040750
 20 1.001297068 0.017568112
 22 1.001440712 0.030999914
 24 0.976130913 0.026859368
 26 1.030515537 0.030406792
 28 1.019913434 0.012426546
 30 1.007508191 0.018144020
 32 1.000840389 0.014410581
 36 1.009490746 0.027356883
 38 1.000717382 0.031302663
 40 0.995928129 0.012163657
 42 1.004756565 0.026210260
 44 0.980569808 0.030890396
 46 0.954980636 0.018081760
 48 1.016536161 0.024605087
 50 1.043544397 0.029266964
 54 0.997314246 0.030387140
 58 1.020275717 0.015869030
 62 0.981352316 0.031724541
 64 0.960029341 0.031048190
 66 0.992561766 0.036953478
 68 1.040453470 0.027550126
 70 1.052111053 0.038523648
 72 1.029108645 0.029433285
 74 1.017874509 0.020715658
 76 1.011075458 0.022618850
 78 0.981327484 0.033772217
 80 1.011681040 0.036537606
 82 1.021218562 0.031945265
 84 0.966714533 0.020385659
 86 0.993703388 0.017998809
 88 1.006463580 0.026270387
 90 0.993065170 0.016300430
 92 1.040721857 0.027057060
 94 1.016875646 0.028217366
 96 1.008351901 0.017999419
 98 1.001761858 0.020895149
100 1.022907586 0.030713082
102 1.002284489 0.023195414
106 0.961412933 0.016323464
108 0.995041627 0.028822118
110 1.052461805 0.021848586
112 1.042349231 0.019883198
114 0.988872032 0.014473414
116 0.998982011 0.015570119
118 0.994615874 0.020277581
120 1.005922186 0.032768641
124 1.000691665 0.020475878
126 0.985790578 0.021894311
128 0.972076995 0.027582301
130 0.998136063 0.015139118
132 1.021269972 0.031410566
134 0.952724410 0.032310033
136 0.988488535 0.024437358
138 0.995898837 0.024609410
""",
    156: """14 0.992310844 0.044379683
 16 0.960321517 0.044453633
 18 0.992286295 0.048809436
 20 1.077839938 0.047549208
 22 0.992230805 0.030220591
 24 0.993467490 0.057595260
 26 0.973222425 0.032766338
 28 1.048644901 0.032581839
 32 1.044137932 0.027264622
 34 0.914234159 0.056176394
 36 1.044912006 0.037546191
 38 1.045378661 0.054868005
 40 1.029996247 0.038785569
 42 1.026387848 0.041103569
 44 0.980652937 0.035599287
 46 0.971396080 0.049877465
 48 1.009096499 0.045921141
 50 1.025910272 0.036755462
 52 0.881349537 0.039368584
 54 1.063178120 0.041820786
 56 1.001553940 0.027861404
 58 1.009147475 0.036696001
 60 0.972959247 0.040604080
 62 0.956738358 0.043376158
 66 0.992167375 0.028199150
 68 0.989954992 0.045238891
 70 0.960287893 0.048256481
 72 0.936040825 0.046256159
 74 0.974398528 0.035433717
 76 1.008748477 0.048043260
 78 0.990558577 0.050892436
 80 1.027579517 0.043963904
 82 0.983312221 0.058572493
 84 1.079451556 0.034890999
 88 0.976494355 0.026653260
 90 0.979050890 0.049249419
 92 1.036111869 0.061197489
 94 0.997376244 0.036817442
 96 0.994142947 0.024550099
 98 0.988024605 0.048652538
100 1.005260310 0.042359616
""",
}
SOURCE_SHA256 = '41727b3a04ce5fa9e8e3e101e95e73a1ec3dda932b73d0df70f98ebf6df6fcf3'


def design(times, frequency):
    phase = 2*np.pi*times*frequency
    return np.column_stack([np.ones_like(phase), np.cos(phase), np.sin(phase)])


def profile(data, frequency, weighted=True):
    weights = 1/data[:, 2] if weighted else np.ones(len(data))
    columns = design(data[:, 0], frequency)
    coefficients = np.linalg.lstsq(weights[:, None]*columns, weights*data[:, 1], rcond=None)[0]
    cost = np.linalg.norm(weights*(data[:, 1]-columns@coefficients))**2
    return float(cost), coefficients


def fit(data, weighted=True):
    grid = np.linspace(30., 117., 871)
    center = min(grid, key=lambda f: profile(data, f, weighted)[0])
    left, right = max(30., center-.1), min(117., center+.1)
    for _ in range(42):
        low, high = (2*left+right)/3, (left+2*right)/3
        if profile(data, low, weighted)[0] <= profile(data, high, weighted)[0]:
            right = high
        else:
            left = low
    frequency = (left+right)/2
    cost, coefficients = profile(data, frequency, weighted)
    return frequency, cost, coefficients


def holdout(data, mask):
    train, test = data[mask], data[~mask]
    freq, _, coeff = fit(train)
    pred = design(test[:, 0], freq)@coeff
    baseline = np.average(train[:, 1], weights=train[:, 2]**-2)
    mse_ratio = sum((pred-test[:, 1])**2)/sum((baseline-test[:, 1])**2)
    return dict(train=len(train), test=len(test), frequency_khz=freq,
                test_squared_error_to_constant_ratio=mse_ratio)


def trace_result(scattering_length):
    data = np.loadtxt(io.StringIO(TABLES[scattering_length]))
    data[:, 0] /= 1000
    data = data[np.argsort(data[:, 0])]
    fr, cost, coeff = fit(data)
    reverse_cost, reverse = profile(data, -fr)
    assert abs(reverse_cost-cost)<1e-10
    np.testing.assert_allclose(reverse, coeff*np.array([1, 1, -1]), atol=2e-13)
    fr0, _, _ = fit(data, False)
    return dict(rows=len(data), published_dimer_depth_mhz={265:6.62, 156:13.8}[scattering_length],
                positive_or_negative_fitted_beat_magnitude_khz=fr, weighted_residual_sum=cost,
                relative_amplitude=float(np.linalg.norm(coeff[1:])/coeff[0]),
                equal_weight_frequency_khz=fr0,
                later_times_holdout=holdout(data, data[:,0]<=np.median(data[:,0])),
                alternating_rows_holdout=holdout(data, np.arange(len(data))%2==0),
                positive_signed_gap_after_plus_4khz_dimer_shift=abs(fr-4),
                negative_signed_gap_after_plus_4khz_dimer_shift=abs(-fr-4))


def fwhm(half_power):
    # Equation (2), first half of the even real pulse; times are microseconds.
    times = (np.arange(16000)+.5)*7/16000
    envelope = np.ones_like(times)
    ramp = times>3
    envelope[ramp] = np.cos(np.pi*(times[ramp]-3)/8)**2
    norm = sum(envelope)
    low, high = 0., 100.
    level = math.sqrt(.5) if half_power else .5
    for _ in range(43):
        freq = (low+high)/2
        value = np.dot(envelope, np.cos(2*np.pi*freq*times/1000))/norm
        if value>level:
            low = freq
        else:
            high = freq
    return low+high   # twice the half width


def compute():
    rows = {str(a):trace_result(a) for a in TABLES}
    return dict(workbook_sha256=SOURCE_SHA256, temperatures_khz_at_1p5_microkelvin=1.380649e-23*1.5e-6/6.62607015e-34/1000,
                pulse_amplitude_fwhm_khz=fwhm(False), pulse_intensity_fwhm_khz=fwhm(True),
                counterfactual_differential_shift_khz=4, traces=rows)


def verify(a, b):
    if isinstance(a, dict):
        assert a.keys()==b.keys()
        for key in a:
            verify(a[key], b[key])
    elif isinstance(a, str):
        assert a==b
    else:
        assert math.isclose(a, b, abs_tol=5e-6, rel_tol=1e-9), (a,b)


if __name__=='__main__':
    path=Path(__file__).with_name('independent_results.json')
    data=compute()
    if sys.argv[1:]==['--check']:
        verify(data,json.loads(path.read_text(encoding='utf-8')))
        print('3557 independent OK')
    elif not sys.argv[1:]:
        path.write_text(json.dumps(data,indent=2)+'\n', encoding='utf-8')
    else:
        raise SystemExit('use --check or no argument')
