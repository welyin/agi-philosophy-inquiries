"""Two isospin coordinates, physical splitting ratios and a third hadron."""
import argparse
import itertools
import json
from pathlib import Path

# BMW 2015 arXiv:1406.4088 table 1. Units MeV, each triple =
# central value, statistical width, systematic width. Sigma QED is a convention.
N_QCD = (2.52, .17, .24)
N_QED = (-1.00, .07, .14)
S_QCD = (8.09, .16, .11)
D_QCD = (2.54, .08, .10)
D_QED = (2.14, .11, .07)
X_QCD = (5.53, .17, .17)
X_QED = (1.14, .16, .09)
N_LAB = (1.29333251, .00000038, 0)
S_LAB = (8.08, .08, 0)
D_LAB = (4.76, .12, .07)


def endpoints(triple):
    mid, stat, syst = triple
    return (mid-stat-syst, mid+stat+syst)


def determinant(row, other):
    return row[0]*other[1]-row[1]*other[0]


def coefficients(row, nucleon, sigma):
    denominator = determinant(nucleon, sigma)
    return determinant(nucleon, row)/denominator, determinant(row, sigma)/denominator


def predict(calibrations, target):
    a, b, s, nlab, slab = calibrations
    u = slab/s
    v = (nlab-a*u)/b
    return target[0]*u+target[1]*v


def compute():
    n = (N_QCD[0], N_QED[0])
    s = (S_QCD[0], 0.)
    d = (D_QCD[0], D_QED[0])
    x = (X_QCD[0], X_QED[0])
    data = {}
    common = [N_QCD, N_QED, S_QCD, N_LAB, S_LAB]
    for label, target, raw in [('D', d, [D_QCD, D_QED]), ('Xi', x, [X_QCD, X_QED])]:
        offset, slope = coefficients(target, n, s)
        corners = [predict(c[:5], c[5:]) for c in
                   itertools.product(*(endpoints(line) for line in common+raw))]
        # Affine u'=u+k*v, v'=v maps each covector (a,b) to (a,b-k*a).
        max_error = 0.
        for shift in (-1.3, .55, 4.1):
            rows = [(a,b-shift*a) for a,b in (target,n,s)]
            shifted = coefficients(*rows)
            max_error = max(max_error, abs(offset-shifted[0]), abs(slope-shifted[1]))
        assert max_error < 2e-13
        slope_box = [f/g for f,g in itertools.product(endpoints(raw[1]),endpoints(N_QED))]
        midpoint = predict([line[0] for line in common],target)
        assert abs(offset*S_LAB[0]+slope*N_LAB[0]-midpoint) < 2e-14
        data[label] = dict(dimensionless_offset=offset, ratio_to_ratio_slope=slope,
                           slope_box=[min(slope_box),max(slope_box)],
                           predicted_gap_MeV=midpoint, gap_box_MeV=[min(corners),max(corners)])
    u = S_LAB[0]/s[0]
    v = (N_LAB[0]-n[0]*u)/n[1]
    data['calibration'] = dict(u=u,v=v, lab_N=N_LAB[0],lab_Sigma=S_LAB[0],
                               D_lab=D_LAB[0],D_lab_box=endpoints(D_LAB),
                               D_lab_minus_central_prediction=D_LAB[0]-data['D']['predicted_gap_MeV'])
    data['one_percent_fractional_electromagnetic_vs_isospin_at_equal_inputs'] = {
        label: .01 * row[1]/s[0] for label, row in [('N',n),('Xi',x),('D',d)]}
    assert data['D']['slope_box'][1] < 0 and data['Xi']['slope_box'][1] < 0
    assert data['D']['gap_box_MeV'][0] < D_LAB[0] < data['D']['gap_box_MeV'][1]
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    out = Path(__file__).with_name('independent_results.json')
    rendered = json.dumps(compute(),ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.check:
        assert json.loads(out.read_text(encoding='utf-8')) == json.loads(rendered)
        print('3125 independent: two calibrated symmetry breakings, ratio slopes and a held-out D doublet checked')
    else:
        out.write_text(rendered,encoding='utf-8')

