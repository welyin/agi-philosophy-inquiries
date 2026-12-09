"""Hold the entire source energy curve fixed; distinguish two neutral inertia probes."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def sum_energy(matrix):
    phases = np.linalg.eigvalsh(matrix)
    return 4 * np.sum(np.sin(phases / 8)**2)


def collective_energy(matrix):
    h_eff = np.sqrt(np.trace(matrix @ matrix).real / 2)
    return 8 * np.sin(h_eff / 8)**2


def stiffness(energy, source, probe):
    # Five-point formula, shared bare inertia; divide by the zero-flux stiffness 1/8.
    ds = 0.004
    values = [energy(source + s * ds * probe) for s in (-2,-1,0,1,2)]
    return np.dot([-1., 16., -30., 16., -1.], values) * 8 / (12 * ds**2)


def evaluate():
    h, y, z = [np.diag(v) for v in ([1,-1,0,0], [.5,.5,-.5,-.5], [0,0,1/np.sqrt(2),-1/np.sqrt(2)])]
    # Make all matrix entries participate in the spectral calculation.
    fourier = np.exp(2j*np.pi*np.outer(range(4),range(4))/4)/2
    h,y,z = [fourier @ m @ fourier.conj().T for m in (h,y,z)]
    max_difference = max(abs(sum_energy(t*h)-collective_energy(t*h)) for t in np.linspace(-2.,2.,41))
    assert max_difference < 1e-14
    rows = []
    for t in [0.125,0.25,0.55,np.pi/2]:
        u = t/4
        expected = np.array([(1+np.cos(u))/2,1.,np.sinc(u/np.pi),np.sinc(u/np.pi)])
        actual = [stiffness(action,t*h,m) for action in (sum_energy,collective_energy) for m in (y,z)]
        assert np.max(abs(expected - actual)) < 1e-8
        rows.append(dict(flux=float(t), add_Y_Z_speed_ratios=np.sqrt(expected[:2]).tolist(),
                         collective_Y_Z_speed_ratios=np.sqrt(expected[2:]).tolist(),
                         finite_difference_stiffness=actual))
    return dict(max_static_source_difference=max_difference, probe_rows=rows)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    data=evaluate()
    f=HERE/'criterion_results.json'
    if parser.parse_args().check:
        archived=json.loads(f.read_bytes())
        assert archived['max_static_source_difference'] < 1e-14
        assert len(data['probe_rows'])==len(archived['probe_rows'])
        for a,b in zip(data['probe_rows'],archived['probe_rows']):
            for k in a:
                assert np.allclose(a[k],b[k],rtol=2e-8,atol=2e-10)
        print('3344 neutral Hessians verified for equal source energy curves')
    else:
        f.write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
