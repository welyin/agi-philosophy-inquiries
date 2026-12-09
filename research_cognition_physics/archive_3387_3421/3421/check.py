"""Exact finite spectra and transverse Peierls response on a shifted spatial seam."""
import os
for flag in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[flag] = "1"
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def momenta(shape, shift, phase, indices):
    nx,ny,nz = indices
    ky = 2*np.pi*ny/shape[1]
    return ((2*np.pi*nx + shift*ky + phase)/shape[0],
            ky, 2*np.pi*nz/shape[2])


def dispersion(k, th):
    c, s = np.cos(th), np.sin(th)
    return (2*(c*np.sin(k) - s*np.sin(3*k)),
            2*(c*np.cos(k) - 3*s*np.cos(3*k)),
            2*(-c*np.sin(k) + 9*s*np.sin(3*k)))


def bands(th, gain):
    return gain*(np.cos(th)+np.sin(th))*np.array([(np.sqrt(5)-1)/2,(np.sqrt(5)+1)/2])


def bulk_angles(shape, shift, phase):
    idx = np.ix_(*[np.arange(l) for l in shape])
    return momenta(shape,shift,phase,idx)


def energy_torque(ks,th,gain):
    f = [dispersion(k,th)[0] for k in ks]
    df = [-2*(np.sin(th)*np.sin(k)+np.cos(th)*np.sin(3*k)) for k in ks]
    ff = sum(u*u for u in f)
    dff = sum(u*v for u,v in zip(f,df))
    mratio = (np.cos(th)-np.sin(th))/(np.cos(th)+np.sin(th))
    energy, torque = 0., 0.
    for m in bands(th,gain):
        e = np.sqrt(m*m+ff)
        energy -= np.mean(e)
        torque += np.mean((m*m*mratio+dff)/e)
    return float(energy), float(torque)


def equilibrium(ks,th,gain):
    rest = th
    for _ in range(4):
        t = energy_torque(ks,rest,gain)[1]
        d = (energy_torque(ks,rest+.0001,gain)[1]-energy_torque(ks,rest-.0001,gain)[1])/.0002
        rest -= t/d
        if abs(t)<1.e-12:
            break
    assert d < 0 and abs(energy_torque(ks,rest,gain)[1]) < 1.e-12
    return rest


def transverse(ks,q,th,gain):
    assert q[2] == 0.
    fs = [dispersion(k,th)[0] for k in ks]
    ft = [dispersion(k+shift,th)[0] for k,shift in zip(ks,q)]
    z,v,cv = dispersion(ks[2],th)
    fa = sum(u*u for u in fs)
    fb = sum(u*u for u in ft)
    contraction = fs[0]*ft[0] + fs[1]*ft[1] - z*z
    static, pair_min = 0., np.inf
    terms = []
    for m in bands(th,gain):
        e = np.sqrt(m*m+fa)
        ep = np.sqrt(m*m+fb)
        d = e+ep
        w = v*v*(1 + (m*m+contraction)/(e*ep))/4
        pair_min = min(pair_min,np.min(d))
        zero_para = 2*w/d
        static += 2*np.mean(-cv*z/(2*e)-zero_para)
        terms.append((zero_para,d*d))

    def kernel(omega):
        return (static - 2*sum(np.mean(a*omega**2/(d2-omega**2)) for a,d2 in terms)).item()

    return kernel,float(pair_min)


def readouts(cfg,shift,phase):
    shape,th,gain = cfg["shape"], cfg["angle"],cfg["internal_gain"]
    ks = bulk_angles(shape,shift,phase)
    obs = []
    for idx in cfg["spectral_indices"]:
        q = momenta(shape,shift,0.,idx)
        k = momenta(shape,shift,phase,idx)
        kinetic = sum(dispersion(x,th)[0]**2 for x in k)
        charged = np.sqrt(bands(th,gain)**2+kinetic).tolist()
        kernel,threshold = transverse(ks,q,th,gain)
        lo,hi = 0., min(threshold*.99,2*min(bands(th,gain))*.99)
        assert kernel(lo)>0>kernel(hi)
        for _ in range(45):
            mid = (lo+hi)/2
            if kernel(mid)>0:
                lo = mid
            else:
                hi = mid
        windowed = kernel(cfg["driven_frequency"]+1j*cfg["window_half_width"])
        obs.append({"indices":idx,"charge_k":k,"charge_energies_light_heavy":charged,
                    "neutral_q":q,"K_static":kernel(0.),"K_driven":kernel(cfg["driven_frequency"]),
                    "windowed_K_re_im":[windowed.real,windowed.imag],
                    "first_transverse_zero":(lo+hi)/2,"pair_threshold":threshold})
    e,t = energy_torque(ks,th,gain)
    return {"fixed_angle_energy":e,"fixed_angle_torque":t,
            "released_zero_probe_angle":equilibrium(ks,th,gain),"modes":obs}


def actual_matrix(shape,shift,phase,q,amplitude):
    """Walk each original path, including every intermediate seam crossing."""
    count = math.prod(shape)
    positions = np.indices(shape).reshape(3,-1).T
    for axis in range(3):
        eta = (-1.)**positions[:,:axis].sum(axis=1)
        dest = positions.copy()
        product = np.ones(count,complex)
        for length in range(1,4):
            if axis == 2:
                product *= np.exp(1j*amplitude*np.cos(dest @ q))
            if axis == 0:
                seams = dest[:,axis] == shape[axis]-1
                product[seams] *= np.exp(1j*phase)
                dest[seams,1] = (dest[seams,1]+shift) % shape[1]
            dest[:,axis] = (dest[:,axis]+1) % shape[axis]
            if length in (1,3):
                coords = np.ravel_multi_index(dest.T,shape)
                yield axis,length,np.arange(count),coords,-1j*eta*product.copy()


def site_check(cfg):
    shape = cfg["small_shape"]
    s,phase,th,gain = cfg["small_shift"],cfg["extra_charge_phase"],cfg["angle"],cfg["internal_gain"]
    q = np.array(momenta(shape,s,0.,cfg["small_source_index"]))
    ks = bulk_angles(shape,s,phase)
    count = math.prod(shape)
    parity = (-1.)**np.indices(shape).sum(axis=0).ravel()
    mvals = bands(th,gain)
    def evaluate(amp):
        hs = np.zeros((count,count),complex)
        for _,length,rows,cols,amp0 in actual_matrix(shape,s,phase,q,amp):
            hs[rows,cols] += amp0*(np.cos(th) if length == 1 else -np.sin(th))
        hs += hs.conj().T.copy()
        ev = np.sort(np.concatenate([np.linalg.eigvalsh(hs+np.diag(sign*m*parity))
                                     for m in mvals for sign in (-1,1)]))
        return ev, float(np.minimum(0.,ev).sum()/count)
    kinetic = sum(dispersion(x,th)[0]**2 for x in ks)
    analytic = np.sort(np.concatenate([sign*np.sqrt(kinetic+m*m).ravel()
                                        for m in mvals for sign in (-1,1)]))
    full,e = evaluate(0.)
    assert np.max(np.abs(analytic-full)) < 1.e-12
    def curvature(h):
        return 2*(evaluate(h)[1]+evaluate(-h)[1]-2*e)/h**2
    direct = (4*curvature(.0005)-curvature(.001))/3
    expected = transverse(ks,q,th,gain)[0](0.)
    assert abs(direct-expected) < 8.e-7
    return {"max_full_spectrum_error":float(np.max(np.abs(analytic-full))),
            "energy_per_site":e,"real_space_cosine_K":direct,"finite_sea_K":expected}


def training_read(cfg,row):
    shape,th,gain = cfg["shape"],cfg["angle"],cfg["internal_gain"]
    ky = 2*np.pi*row/shape[1]
    phi = np.angle(np.exp(1j*(cfg["extra_charge_phase"]+cfg["row_shift"]*ky)))
    pre = bands(th,gain)[0]**2 + dispersion(ky,th)[0]**2
    def line(phi_trial):
        return np.sqrt(pre+dispersion((2*np.pi+phi_trial)/shape[0],th)[0]**2)
    obs = line(phi)
    endpoints = []
    for sign in (-1,1):
        lo,hi = -np.pi,np.pi
        target = obs + sign*cfg["training_energy_half_width"]
        assert line(lo)<target<line(hi)
        for _ in range(48):
            mid = (lo+hi)/2
            if line(mid)<target:
                lo = mid
            else:
                hi = mid
        endpoints.append((lo+hi)/2)
    assert max(abs(x-phi) for x in endpoints)<cfg["phase_error_per_read"]
    return {"row":row,"light_line":obs,"winding_phase":phi,"phase_interval":endpoints}


def sign_interval(cfg,shift,row,phase_range):
    """Cover the allowed flux interval using a uniform spectral Lipschitz bound."""
    shape, th, gain = cfg["shape"],cfg["angle"],cfg["internal_gain"]
    z = cfg["driven_frequency"] + 1j*cfg["window_half_width"]
    lo, hi = phase_range
    q = momenta(shape,shift,0.,(1,row,0))
    ks = bulk_angles(shape,shift,(lo+hi)/2)
    fs = [dispersion(k,th)[0] for k in ks]
    ft = [dispersion(k+inc,th)[0] for k,inc in zip(ks,q)]
    vbound = 2*(abs(np.cos(th))+3*abs(np.sin(th)))/shape[0]
    fz,vz,cz = dispersion(ks[2],th)
    bound = 0.
    for m in bands(th,gain):
        e = np.maximum(m,np.sqrt(m*m+sum(u*u for u in fs))-vbound*(hi-lo)/2)
        ep = np.maximum(m,np.sqrt(m*m+sum(u*u for u in ft))-vbound*(hi-lo)/2)
        gap = e+ep-abs(z)
        assert np.min(gap)>0
        bound += vbound*np.mean(abs(cz*fz)/e**2 + vz**2*((1/e+1/ep)/gap+4/gap**2))
    n = max(1,math.ceil((hi-lo)*bound/(2*.0001)))
    step = (hi-lo)/n
    samples = [transverse(bulk_angles(shape,shift,lo+(j+.5)*step),q,th,gain)[0](z).real
               for j in range(n)]
    return {"row":row,"derivative_bound":float(bound),"interval_cells":n,
            "Re_K_interval":[min(samples)-bound*step/2,max(samples)+bound*step/2]}


def run(cfg):
    shape,s,alpha = cfg["shape"],cfg["row_shift"],cfg["extra_charge_phase"]
    assert s%2==0 and all(x%2==0 for x in shape)
    readings = [training_read(cfg,r) for r in cfg["training_row_indices"]]
    training = [v["winding_phase"] for v in readings]
    error=cfg["phase_error_per_read"]
    assert 2*error < 2*np.pi/shape[1]
    candidates=[n for n in range(0,shape[1],2)
                if abs(np.angle(np.exp(1j*(training[1]-training[0]-n*2*np.pi/shape[1]))))<=2*error]
    assert candidates == [s]
    control_alpha = training[1]
    fitted = readouts(cfg,s,alpha)
    control = readouts(cfg,0,control_alpha)
    untwisted = readouts(cfg,s,0.)
    assert np.allclose(fitted["modes"][1]["charge_energies_light_heavy"],
                       control["modes"][1]["charge_energies_light_heavy"])
    assert fitted["modes"][0]["windowed_K_re_im"][0] < 0 < fitted["modes"][1]["windowed_K_re_im"][0]
    covers = [sign_interval(cfg,s,row,readings[0]["phase_interval"]) for row in (-1,1)]
    covers.append(sign_interval(cfg,0,-1,readings[1]["phase_interval"]))
    assert covers[0]["Re_K_interval"][1] < 0 < min(c["Re_K_interval"][0] for c in covers[1:])
    return {"training_energy_and_phase":readings,"compatible_even_shift":candidates,
            "finite_calibration_error_sign_enclosures_seam_minus_plus_rectangle":covers,
            "neutral_winding_phases":{str(r):float(np.angle(np.exp(1j*s*2*np.pi*r/shape[1])))
                                      for r in (-1,1,2)},
            "x_return_steps_shifted":shape[0]*shape[1]//math.gcd(shape[1],s),
            "x_return_steps_rectangle":shape[0],"physical_seam":fitted,
            "rectangle_matching_training_plus_one":{"compensating_charge_phase":control_alpha,**control},
            "same_seam_zero_charge_phase":untwisted,"small_direct_test":site_check(cfg)}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        assert np.isclose(a,b,rtol=2.e-8,atol=1.e-7), (a,b)


if __name__ == "__main__":
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    data = run(cfg)
    path = HERE/"results.json"
    if "--check" in sys.argv:
        compare(data,json.loads(path.read_text(encoding="utf8")))
        print("3421 translated seam, charged levels and finite neutral Peierls response verified.")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
