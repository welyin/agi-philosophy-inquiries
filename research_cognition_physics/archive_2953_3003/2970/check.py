"""One finite-band symbol generates heat current, traction and interval entropies."""
import argparse
import json
import math

from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())
REF=json.loads((HERE/CFG["bond_reference"]).read_bytes())
SHORT_BOND = REF["single_bond_half_gap_at_l_over_a_0p9"]
LONG_BOND = REF["single_bond_half_gap_at_l_over_a_1p1"]
J = math.sqrt(SHORT_BOND*LONG_BOND)
A=CFG["reference_spacing"]
LOG_STRAIN_SLOPE = math.log(SHORT_BOND/LONG_BOND)/(0.2*A)
TEMP_MIN=min(CFG["cold_training_T"])
SPEC=CFG["lengths"]


def prob(e,t):
    return .5*(1-np.tanh(e/(2*t)))


def binary(x):
    x=np.clip(np.asarray(x),0.,1.)
    y=np.maximum(x,1e-300)
    z=np.maximum(1-x,1e-300)
    return -x*np.log(y)-(1-x)*np.log(z)


def mesh(npan,npt):
    z,w=np.polynomial.legendre.leggauss(npt)
    length=math.pi/npan
    k=(length*(np.arange(npan)[:,None]+(1+z)/2)).ravel()
    weights=np.tile(w/(4*npan),npan) # equals dk / (2*pi)
    return k,weights


# High-order finite cells in energy for inversion of the one-direction energy flow.
eu,wu=np.polynomial.legendre.leggauss(96)
ep=J*(1+eu)
def stream(t):
    return float(J/math.pi*(wu@(ep*prob(ep,t))))


def invert(fn,y,lo=0.0005,hi=.4):
    assert fn(lo)<=y<=fn(hi),(y,fn(lo),fn(hi))
    for _ in range(57):
        mid=(lo+hi)/2
        if fn(mid)<y: lo=mid
        else: hi=mid
    return (lo+hi)/2


def pressure_part(t,k,w):
    e=-2*J*np.cos(k)
    return LOG_STRAIN_SLOPE*float(w@(e*prob(e,t)))


def cft_entropy_difference(m,n,tl,tr):
    v=2*J*A
    return sum(math.log(math.sinh(math.pi*t*n*A/v)/math.sinh(math.pi*t*m*A/v))/6 for t in [tl,tr])


def invert_both(heat,force,k,w):
    # For positive current TL > TR, pressure increases along the entire fixed-current curve.
    def tleft(tr):
        return invert(stream,heat+stream(tr))
    def fcurve(tr):
        return pressure_part(tr,k,w)+pressure_part(tleft(tr),k,w)
    tr=invert(fcurve,force,.001,.15)
    return tleft(tr),tr


def branch(tl,tr,phase,k,w):
    e=-2*J*np.cos(k); vel=2*J*np.sin(k)
    fl=prob(e,tl);fr=prob(e,tr)
    # Nonzero Fourier harmonics are complex if the two incoming distributions differ.
    coeff=phase@(w*fl)+phase.conj()@(w*fr)
    heat=float(w@(e*vel*(fl-fr)))
    assert abs(heat-(stream(tl)-stream(tr)))<3e-15
    traction=pressure_part(tl,k,w)+pressure_part(tr,k,w)
    assert abs(traction+2*J*LOG_STRAIN_SLOPE*coeff[1].real)<2e-14
    assert abs(coeff[0]-.5)<1e-14 and abs(w@(vel*(fl-fr)))<1e-14
    spectra={}
    for length in SPEC:
        ix=np.arange(length);d=ix[None,:]-ix[:,None]
        c=coeff[abs(d)]
        c=np.where(d>=0,c,c.conj())
        vals=np.linalg.eigvalsh(c)
        spectra[str(length)]=float(binary(vals).sum())
    ds={}
    for m,n in zip(SPEC[1:],SPEC[2:]):
        actual=spectra[str(n)]-spectra[str(m)]; continuum=cft_entropy_difference(m,n,tl,tr)
        ds[f"{m}-{n}"]=dict(actual=actual,CFT=continuum,residual=actual-continuum)
    cft=math.pi*(tl**2-tr**2)/12
    tail=sum(t*(2*J+t)*math.exp(-2*J/t)/math.pi for t in (tl,tr))
    assert abs(heat-cft)<tail+3e-16
    return dict(temperatures=[tl,tr],heat_current=heat,number_current=0,
                low_temperature_heat=cft,low_temperature_heat_error=heat-cft,
                heat_band_tail_bound=tail,material_bond_force=traction,
                entropy_nats=spectra,entropy_length_difference=ds)


def finite_banks(configurations):
    """Two initially disconnected open Gibbs blocks, then one physical join."""
    half=CFG["finite_sites_per_reservoir"]; total=2*half
    span=CFG["finite_calorimeter_window"]; when=CFG["finite_read_center_time"]
    def sine(n):
        angles=math.pi*np.arange(1,n+1)/(n+1)
        orbitals=math.sqrt(2/(n+1))*np.sin(np.outer(np.arange(1,n+1),angles))
        return orbitals,-2*J*np.cos(angles)
    whole,ew=sine(total)
    side,es=sine(half)
    def map_to_initial(sites,time):
        local=(whole[sites,:]*np.exp(-1j*ew*time))@whole.T
        return np.c_[local[:,:half]@side,local[:,half:]@side]
    center=np.arange(half-24,half+24)
    amp=map_to_initial(center,when)
    zz,ww=np.polynomial.legendre.leggauss(8)
    rate_kernels=[]
    for z in zz:
        lines=map_to_initial([half-1,half+1],when+span*z/2)
        rate_kernels.append(-2*J**2*np.imag(lines[1]*lines[0].conj()))
    out={}
    for title,(tl,tr) in configurations.items():
        f=np.r_[prob(es,tl),prob(es,tr)]
        rho=(amp*f)@amp.conj().T
        ent={}
        for n in SPEC:
            start=(48-n)//2
            ent[str(n)]=float(binary(np.linalg.eigvalsh(rho[start:start+n,start:start+n])).sum())
        cur=-2*J**2*rho[25,23].imag
        force=-2*J*LOG_STRAIN_SLOPE*rho[24,23].real
        transfer=span/2*np.dot(ww,np.asarray(rate_kernels)@f)
        out[title]=dict(block_entropy_nats=ent, instantaneous_right_heat_in=float(cur),
                        bond_force=float(force), finite_right_bank_energy_rise=float(transfer),
                        time_averaged_heat_in=float(transfer/span))
    return out


def calculate():
    npan=CFG["quadrature_panels_per_half_band"]; npt=CFG["gauss_nodes_per_panel"]
    k,w=mesh(npan,npt)
    phase=np.exp(1j*np.outer(np.arange(max(SPEC)),k))
    tl,tr=CFG["cold_training_T"]
    base=branch(tl,tr,phase,k,w)
    new_t=CFG["same_current_hot_temperature"]
    new_r=invert(stream,stream(new_t)-base["heat_current"])
    warm=branch(new_t,new_r,phase,k,w)
    high=branch(*CFG["warm_holdout_T"],phase,k,w)
    smallk,smallw=mesh(80,8)
    f=warm["material_bond_force"];heat=warm["heat_current"]
    fhw=CFG["force_halfwidth"];qhw=CFG["direct_heat_current_halfwidth"]
    corners=[invert_both(heat+i*qhw,f+j*fhw,smallk,smallw) for i in [-1,1] for j in [-1,1]]
    ranges=[[min(p[r] for p in corners),max(p[r] for p in corners)] for r in [0,1]]
    assert ranges[0][0]<new_t<ranges[0][1] and ranges[1][0]<new_r<ranges[1][1]
    # Cauchy discs about real subpanel midpoints have |Im epsilon/T| < pi/2.
    radius=CFG["complex_disk_radius"];h=math.pi/(2*npan)
    assert 2*J*math.sinh(radius)/TEMP_MIN<math.pi/2
    frac=h/radius
    coeff_err=(2*math.exp((max(SPEC)-1)*radius)*frac**(2*npt)/(1-frac)+
               CFG["fourier_coefficient_numerical_rounding_allowance"])
    meter=CFG["block_covariance_entry_operator_estimation_error"]
    logtol=-math.log1p(-CFG["calibrated_relative_temperature_and_hopping_halfwidth"])
    bounds={}
    for n in SPEC:
        delta=n*(coeff_err+meter)+logtol/2
        bounds[str(n)]=float(n*binary(delta))
    assert abs(base["heat_current"]-warm["heat_current"])<1e-15
    assert abs(f-base["material_bond_force"])>2*fhw
    assert abs(base["entropy_nats"]["24"]-warm["entropy_nats"]["24"])>2*bounds["24"]
    finite=finite_banks({"cold":base["temperatures"],"matched_current":warm["temperatures"]})
    return dict(J=J,fermi_velocity=2*J*A,cold=base,matched_current=warm,high_temperature=high,finite_banks=finite,
                matched_current_inversion_temperature_intervals=ranges,
                nominal_numerical_fourier_entry_bound=coeff_err,certified_entropy_read_halfwidth=bounds)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for i in a: compare(a[i],b[i])
    else: np.testing.assert_allclose(a,b,rtol=1e-10,atol=5e-12)


if __name__=="__main__":
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write",action="store_true");g.add_argument("--check",action="store_true")
    args=p.parse_args();out=calculate();path=HERE/"results.json"
    if args.write: path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    else:
        compare(out,json.loads(path.read_bytes()))
        print("2970 finite-band force/current inversion, Gaussian entropy and continuum holdouts verified")
