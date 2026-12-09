"""Recover energy transport matrices from finite momentum and polarization readouts."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
ALPHA = [np.kron(X, a) for a in (X,Y,Z)]
BETA = np.kron(Z, np.eye(2))


def register():
    # Ordered positions of the one down spin in A,W,B, with two unbroken energy bonds.
    data = []
    for j in (1,2):
        s = np.eye(3)
        s[[0,j]] = s[[j,0]]
        data.append(.5*s-.25*np.eye(3))
    return sum(data)


def hardware(cfg, skew):
    mass, u = np.linalg.eigh(cfg['rest_offset_in_J']*np.eye(3)+register())
    np.testing.assert_allclose(mass, [1,2,2.5])
    signs = u @ np.diag([1,-1,1]) @ u.T
    onsite = np.kron(BETA, u @ np.diag(mass) @ u.T)
    axis = [np.kron(a,np.eye(3)) for a in ALPHA]
    axis[1] = np.sqrt(1-skew**2)*axis[1]+skew*np.kron(ALPHA[0],signs)
    return onsite, axis, u


def band(onsite, axis, k):
    return onsite + sum(np.sin(v)*a for a,v in zip(axis,k))


def physical_read(onsite,axis,k,i,carrier):
    # Differentiate the exact degree-two trigonometric polynomial by five Fourier samples.
    d = onsite.shape[0]
    vals = []
    for n in range(5):
        q = k.copy()
        q[i] += 2*np.pi*n/5
        full = carrier*np.eye(d) + band(onsite,axis,q)
        vals.append(full @ full / 2)
    coeff = np.fft.fft(vals,axis=0)/5
    result = np.tensordot(1j*np.array([0,1,2,-2,-1]),coeff,axes=(0,0))
    residual = result-carrier*np.cos(k[i])*axis[i]
    return (residual+residual.conj().T)/2


def tomography(a):
    n = a.shape[0]
    eye = np.eye(n,dtype=complex)
    def measure(v):
        return float(np.vdot(v,a @ v).real)
    diag = np.array([measure(v) for v in eye])
    restored = np.diag(diag).astype(complex)
    for r in range(n):
        for s in range(r+1,n):
            avg = (diag[r]+diag[s])/2
            re = measure((eye[r]+eye[s])/np.sqrt(2))-avg
            im = avg-measure((eye[r]+1j*eye[s])/np.sqrt(2))
            restored[r,s] = re+1j*im
            restored[s,r] = re-1j*im
    return restored


def compute(cfg):
    assert json.loads((HERE/cfg['original_energy_bonds']).read_bytes())['drive_g_over_J']==.0625
    hold = np.pi*np.array(cfg['late_momentum_in_pi'])
    n = cfg['lattice_sites_per_axis']
    ang = np.pi*cfg['calibration_axis_angle_in_pi']
    assert np.allclose(n*np.r_[hold, ang]/(2*np.pi),np.rint(n*np.r_[hold, ang]/(2*np.pi)))
    s = np.sin(hold)
    k0 = np.zeros(3)
    out = {}
    for name, skew in [('common',0.), ('rival',cfg['rival_shear'])]:
        m, axis, u = hardware(cfg,skew)
        def read(k,i):
            return tomography(physical_read(m, axis, k, i, cfg['carrier_baseline_in_J']))/np.cos(k[i])
        offset = [read(k0,i) for i in range(3)]
        coeff = [[None]*3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                plus = ang*np.eye(3)[j]
                coeff[i][j] = (read(plus,i)-read(-plus,i))/(2*np.sin(ang))
                np.testing.assert_allclose(coeff[i][j],(axis[i]@axis[j]+axis[j]@axis[i])/2,atol=7e-13)
        reconstructed = m@m + 2*sum(x*d for x,d in zip(s,offset))
        reconstructed += sum(s[i]*s[j]*coeff[i][j] for i in range(3) for j in range(3))
        exact = band(m,axis,hold)
        np.testing.assert_allclose(reconstructed,exact@exact,atol=1e-12)
        rest = np.linalg.eigvalsh(cfg['rest_offset_in_J']*np.eye(3)+register())
        lines = []
        for j in range(3):
            frame = np.kron(np.eye(4), u[:,j:j+1])
            vals = np.linalg.eigvalsh(frame.T @ exact @ frame)
            lines.append(float(vals[-1]))
            np.testing.assert_allclose(frame.T @ reconstructed @ frame, vals[-1]**2*np.eye(4), atol=5e-12)
        out[name] = {'positive_band_detunings_at_oblique_station': lines,
                     'clock_gap_2_minus_1':lines[1]-lines[0], 'clock_gap_3_minus_2':lines[2]-lines[1],
                     'xy_entry_by_rest_sector':[float(np.vdot(u[:,j],coeff[0][1][:3,:3] @ u[:,j]).real) for j in range(3)],
                     'rest_gaps':np.diff(rest).tolist()}
    d=12
    delta=(1+2*np.sqrt(2)*(d-1))*cfg['op_single_expectation_error_including_carrier_subtraction']
    delta_g=delta/(abs(np.sin(ang))*abs(np.cos(ang)))
    bound=cfg['mass_squared_rest_error']+2*sum(abs(s))*delta+sum(abs(s))**2*delta_g
    # Every nominal positive detuning exceeds one at the held-out station; Weyl bound for H^2.
    line_bound=bound/(1+np.sqrt(1-bound))
    assert abs(out['common']['clock_gap_2_minus_1']-out['rival']['clock_gap_2_minus_1']) > 4*(line_bound+cfg['spectroscopy_line_halfwidth'])
    return {'materials':out, 'energy_current_norm_halfwidth':delta,'coefficient_norm_halfwidth':delta_g,
            'squared_dispersion_norm_halfwidth':bound,'positive_line_halfwidth':line_bound}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,atol=2e-11,rtol=2e-10)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--write',action='store_true')
    group.add_argument('--check',action='store_true')
    args=p.parse_args()
    data=compute(json.loads((HERE/'inputs.json').read_bytes()))
    f=HERE/'results.json'
    if args.write:
        with f.open('x',encoding='utf8') as stream:
            json.dump(data,stream,indent=2,allow_nan=False)
            stream.write('\n')
    else:
        compare(data,json.loads(f.read_bytes()))
        print('3006: finite transport tomography, directional rival and three-band holdout checked')
