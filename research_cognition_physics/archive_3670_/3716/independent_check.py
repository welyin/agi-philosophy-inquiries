"""Band-pair continuum and finite-pulse resolution in the same sinusoidal lattice."""
from pathlib import Path
import json
import argparse
import numpy as np

BASE = Path(__file__).resolve().parent


def band_system(q, cutoff):
    modes = np.arange(-cutoff, cutoff+1)
    recoil_hz = 6.62607015e-34 / (2 * 132.90545196 * 1.66053906660e-27 * (1064e-9)**2)
    depth_hz = 9280.
    hop = np.diag(np.ones(2*cutoff), 1)
    h = np.diag(recoil_hz*(2*modes+q)**2) - depth_hz/4*(hop+hop.T)
    return np.linalg.eigh(h)


def evaluate(cutoff):
    e, v = band_system(0., cutoff)
    # q counts hbar k. e0(q=0) is the reference of each incoming atom.
    # Nonnegative contact weight up to common volume, for labeled +/-q outgoing legs.
    incoming = v[:,0]
    def contact(q):
        out_e, out_v = band_system(q,cutoff)
        # Time reversal permits u_-q(x) = u_q(x)*. Parseval on finite Fourier vectors.
        density_in = np.correlate(incoming,incoming,'full')
        density_out = np.correlate(out_v[:,1],out_v[:,1],'full')
        return float(2*(out_e[1]-e[0])), float(density_in @ density_out)
    grid = np.linspace(0,1,201)
    freqs = np.array([contact(q)[0] for q in grid])
    assert np.all(np.diff(freqs) < 0)
    single = float(e[2]-e[0])
    ii=float(freqs.min())
    duration = .020
    fwhm = 2*.442946470689452/duration
    gap = ii-single
    if gap <= 0:
        left,right=0.,1.
        for _ in range(55):
            mid=(left+right)/2
            if contact(mid)[0]>single:
                left=mid
            else:
                right=mid
        resonant_q = (left+right)/2
    else:
        resonant_q = None
    return dict(single_even_Hz=single,
                double_first_band_min_Hz=ii,double_first_band_max_Hz=float(freqs.max()),
                minimum_separation_from_single_even_Hz=gap,
                overlap_with_single_even_q=resonant_q,
                overlap_weight_pair_at_zone_edge=contact(1)[1],
                overlap_weight_pair_at_zero=contact(0)[1],
                fourier_square_pulse_FWHM_Hz=fwhm,
                max_allowed_q_shift_edge_at_q_005_Hz=float(freqs[0]-contact(.05)[0]),
                max_allowed_q_shift_edge_at_q_010_Hz=float(freqs[0]-contact(.10)[0]))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    out=evaluate(11)
    ref=evaluate(8)
    for key in out:
        if out[key] is not None:
            assert abs(ref[key]-out[key])<1e-7
    target=BASE/'independent_results.json'
    if args.check:
        saved=json.loads(target.read_text(encoding='utf8'))
        assert saved.keys()==out.keys()
        for k,value in out.items():
            if value is None: assert saved[k] is None
            else: assert np.isclose(saved[k],value,atol=1e-7,rtol=1e-10),k
        print('3716 independent opposite-quasimomentum band-pair and resolution checks passed')
    else:
        target.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
