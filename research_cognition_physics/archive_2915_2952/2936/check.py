"""Spin-1 Raman recoil bands and an independent short-time mechanical curvature."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FZ = np.diag([-1., 0., 1.])
FX = (np.diag([1.,1.],1)+np.diag([1.,1.],-1))/math.sqrt(2)


def spin_band(x,d,u,detuning=0.,scalar=0.):
    kinetic = (x*x+scalar)*np.eye(3)
    return kinetic+(4*x+detuning)*FZ+d*(FZ@FZ)+u*FX


def curvature(d,u):
    split = math.hypot(d,2*u)
    bright = (1-d/split)/2
    odd_gap = (d+split)/2
    return 1-16*bright/odd_gap


def ground(x,d,u,detuning=0.):
    return float(np.linalg.eigvalsh(spin_band(x,d,u,detuning))[0])


def derivative_curvature(d,u):
    # 5-point numerical derivative is of the actual three-state eigenenergy.
    dx = .002
    f = [ground(x*dx,d,u) for x in [-2,-1,0,1,2]]
    return (-f[0]+16*f[1]-30*f[2]+16*f[3]-f[4])/(24*dx**2)


def trap(freq,r):
    f1,f2 = freq
    diag, off = (f1*f1+f2*f2)/2, (f1*f1-f2*f2)/2
    root = np.diag([math.sqrt(r),1.])
    modes = np.sqrt(np.linalg.eigvalsh(root@np.array([[diag,off],[off,diag]])@root))
    return dict(directional_short_time_Hz=math.sqrt(r*diag),
                full_planar_normal_modes_Hz=list(modes),
                offdiagonal_trap_stiffness_Hz2=off)


def illustrative_scalar_bridge(inp,d,u):
    # A bounded scalar loading of every band, with zero second derivative at x=0.
    # All bands at a given x are shifted by the same scalar.
    blocks = []
    shift = []
    for x in inp["illustrative_fixed_momenta_k_L"]:
        h = spin_band(x,d,u)
        weight = x**4/(1+x**4)
        w, z = np.linalg.eigh(h)
        other, zz = np.linalg.eigh(spin_band(x,d,u,scalar=.3*weight))
        np.testing.assert_allclose(other-w,.3*weight,atol=2e-14,rtol=0)
        np.testing.assert_allclose(abs(z.T@zz),np.eye(3),atol=1e-13)
        blocks.extend(w)
        shift.extend([weight]*3)
    e,load = np.array(blocks),np.array(shift)
    rows = []
    for b in inp["illustrative_inverse_temperatures_per_E_L"]:
        def free(eta):
            v = e+eta*load
            low = v.min()
            return low-math.log(float(np.exp(-b*(v-low)).sum()))/b
        prob = np.exp(-b*(e-e.min()))
        slope = float(prob@load/prob.sum())
        numerical = (free(.0001)-free(-.0001))/.0002
        assert abs(numerical-slope)<2e-9
        rows.append(slope)
    return dict(derivative_of_F_in_E_L=rows, hot_minus_cold_work_derivative=rows[0]-rows[1])


def run(p):
    data,holdout,constants = p["source_inputs"],p["holdout"],p["units"]
    mass = constants["mass_unit_kg"]*constants["rubidium87_mass_u"]
    wl = data["wavelength_nm"]*1e-9
    ql = 2*math.pi*math.sin(math.radians(data["inter_beam_degrees"])/2)/wl
    er_hz = constants["planck_J_s"]*ql**2/(8*math.pi**2*mass)
    d = 4+data["zero_spin_lowering_Hz"]/er_hz
    u = data["static_spectroscopy_omega0_E_L"]
    r = curvature(d,u)
    assert d>16 and abs(derivative_curvature(d,u)-r)<3e-8
    u_min = .5*d*math.sqrt((1+math.sqrt(2))**2-1)
    r_min = 1-16*(3-2*math.sqrt(2))/d
    assert abs(curvature(d,u_min)-r_min)<1e-13
    assert all(curvature(d,v)>=r_min-1e-14 for v in np.logspace(-3,4,201))
    f = data["trap_principal_Hz_mechanical"]
    freq = trap(f,r)
    freqs = [trap([f[0]+s*data["trap_sds_Hz_mechanical"][0],
                   f[1]+t*data["trap_sds_Hz_mechanical"][1]],r)
             ["directional_short_time_Hz"] for s in [-1,1] for t in [-1,1]]
    meas,err = holdout["m_over_mstar"],holdout["quoted_errors"]
    residual = meas[0]-r
    assert meas[0]-2*err[0]<r<meas[0]-err[0]
    return dict(recoil_k_per_m=ql,recoil_energy_over_h_Hz=er_hz,
                separation_D_in_E_L=d,nominal_inverse_mass=r,
                nominal_x_coupling_if_half_recoil_slope=1-(1-r)/4,
                all_static_couplings_bounds=[r_min,1],minimum_at_omega0_E_L=u_min,
                predicted_trap=freq,
                directional_Hz_with_only_reported_trap_widths=[min(freqs),max(freqs)],
                bare_trap=trap(f,1.), holdout_static_inverse_mass=meas[0],
                holdout_minus_nominal=residual, residual_in_reported_widths=residual/err[0],
                nominal_common_quadratic_shift_interval_two_widths=[residual-2*err[0],residual+2*err[0]],
                halfwidth_count_separating_driven_readouts_from_static_lower_bound=[
                    (r_min-m)/s for m,s in zip(meas[1:],err[1:])],
                illustrative_scalar_free_energy=illustrative_scalar_bridge(p["checks"],d,u))


def cmp(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for name in a:
            cmp(a[name],b[name])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for i,j in zip(a,b):
            cmp(i,j)
    else:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=3e-12),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=run(json.loads((HERE/"inputs.json").read_bytes()))
    dest=HERE/"results.json"
    if args.write:
        dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")
    else:
        cmp(out,json.loads(dest.read_bytes()))
        print("2936: reconstructed recoil curvature, mechanical holdout and scalar freedom verified")
