"""Static phase measurement, conditional photon calorimetry and reciprocal supports."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
CORNERS=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]])
AXES=[0,1,0,1]
SIGNS=[1,1,-1,-1]


def ring(a, phi):
    parts=[]
    derivatives=[]
    for j,i in enumerate(AXES):
        s=(j+1)%4
        m=np.zeros((4,4),complex)
        m[s,j]=-a[i]*np.exp(1j*phi/4)
        m[j,s]=m[s,j].conjugate()
        parts.append(m)
        d=m.copy()
        d[s,j]*=1j
        d[j,s]=d[s,j].conjugate()
        derivatives.append(d)
    return sum(parts),parts,derivatives


def mean(psi,operator):
    return np.vdot(psi,operator@psi).real


def fit(a,phi,step):
    h,parts,derivatives=ring(a,phi)
    e,v=np.linalg.eigh(h)
    g=v[:,0]
    loads=np.array([mean(g,ring(a,phi+s*step)[0])-e[0] for s in [-1,1]])
    energy_cal=(loads[1]-loads[0])/(8*np.sin(step/4))
    readings=[mean(g,j) for j in derivatives]
    assert np.allclose(readings,energy_cal,atol=2e-14)
    equilibrated=[np.linalg.eigvalsh(ring(a,phi+s*step)[0])[0] for s in [-1,1]]
    return g,energy_cal,{"frozen_state_flux_works":loads,"static_current_fit":energy_cal,
                         "cold_spectrum_secant":(equilibrated[1]-equilibrated[0])/(2*step),
                         "reference_internal_energy":e[0]},parts,readings


def modes(winding,shape,gamma,U,q,j,g,I,parts,edge_current,T,tau,bare):
    vol=np.prod(shape)
    k=2*np.pi*np.array(winding)/shape
    b=2*gamma*np.sin(k/2)
    omega=np.linalg.norm(b)
    n=b/omega
    seed=np.array([1.,0.,0.])
    u=seed-n*(n@seed)
    u/=np.linalg.norm(u)
    v=np.cross(n,u)
    f=np.array([np.exp(-1j*k[0]/2)*(1-np.exp(-1j*k[1])),
                np.exp(-1j*k[1]/2)*(np.exp(-1j*k[0])-1),0.j])
    predicted=I*np.sqrt(U)*f
    # Independent microscopic sum over four internal bonds and twelve transporting terms.
    direct=np.zeros(3,complex)
    for l,(i,s) in enumerate(zip(AXES,SIGNS)):
        midpoint=(CORNERS[l]+CORNERS[(l+1)%4])/2
        direct[i]+=np.sqrt(U[i])*s*edge_current[l]*np.exp(-1j*k@midpoint)
    form=np.sum(abs(g)**2*np.exp(-1j*(CORNERS@k)))
    direct+=2*form*np.sqrt(U)*j*np.sin(k/2)
    sector_energy=np.zeros(3)
    for i,mat in zip(AXES,parts):
        sector_energy[i]+=mean(g,mat)
    recoil=2*np.sum(j*(1-np.cos(k)))
    channels=[]
    for direction in [u,v]:
        amp=q*(direction@predicted)/np.sqrt(2*vol*omega)
        np.testing.assert_allclose(amp,q*(direction@direct)/np.sqrt(2*vol*omega),atol=1e-15)
        nu=q*q*U*direction**2/(2*vol*omega)
        recoil_correction=nu@(2*j*np.cos(k)-sector_energy)
        measured=(np.sum((1-nu)*(sector_energy-2*j*np.cos(k)))-np.sum(sector_energy-2*j))
        assert abs(measured-recoil-recoil_correction)<2e-15
        leak=np.sqrt(-np.expm1(-nu))
        h=2*tau+2*sum(bare)
        offblock=2*tau*max(leak[:2])+2*(bare@leak)
        remainder=offblock*T*np.expm1(h*T)
        leading=abs(amp)*T*np.sinc(omega*T/(2*np.pi))
        channels.append({"V_times_initial_probability_over_t2":vol*abs(amp)**2,
                         "readback_link_occupancy_correction":recoil_correction,
                         "kinetic_switch_work_above_blank":measured,
                         "photon_plus_readback_energy":omega+measured,
                         "finite_probability_interval_times_1e18":[1e18*max(0,leading-remainder)**2,
                                                                  1e18*(leading+remainder)**2]})
    rates=np.array([c["V_times_initial_probability_over_t2"] for c in channels])
    dark=np.cross(n,(predicted*np.exp(1j*(k[0]+k[1])/2)).imag)
    if np.linalg.norm(dark)>1e-12:
        dark/=np.linalg.norm(dark)
        assert abs(dark@direct)<1e-13
    return {"winding":winding,"omega":omega,"matter_recoil_bare_band":recoil,
            "channels_u_v":channels,"u_fraction":rates[0]/rates.sum() if rates.sum()>1e-20 else None,
            "first_integral_total_probability":rates.sum()*T**2*np.sinc(omega*T/(2*np.pi))**2/vol}


def mount(cfg,a,g,I,phi,sx):
    beta=cfg["external_loop_phase_at_reference"]
    angle=np.deg2rad(cfg["reference_tilt_degrees"])
    M=cfg["source_mass"]
    freq=cfg["source_frequency"]
    width=np.sqrt(1/(2*M*freq))
    damp=np.exp(-(beta*width)**2/32)
    step=cfg["finite_difference_step"]
    nodes,weights=np.polynomial.hermite.hermgauss(16)
    weights/=np.sqrt(np.pi)
    def relative_energy(eta,tilt,center,chirality,slope_tracks_geometry):
        aa=a.copy()
        if slope_tracks_geometry:
            aa[0]*=np.exp(eta+(sx*sx/2)*(1-np.exp(2*eta)))
        area=np.exp(eta)*np.cos(tilt)/np.cos(angle)
        state=g if chirality==1 else g.conj()
        vals=[]
        for node in nodes:
            coil=center+np.sqrt(2)*width*node
            total_phase=chirality*phi+beta*(coil*area-1)
            vals.append(mean(state,ring(aa,total_phase)[0]))
        return weights@vals
    def odd(coords,tracking):
        return (relative_energy(*coords,1,tracking)-relative_energy(*coords,-1,tracking))/2
    def actual(tracking):
        base=np.array([0.,angle,1.])
        forces=[]
        for axis in np.eye(3):
            forces.append(-(odd(base+step*axis,tracking)-odd(base-step*axis,tracking))/(2*step))
        curve=[]
        for eta in [-step,step]:
            curve.append(odd([eta,angle,np.exp(-eta)],tracking))
        return np.r_[forces,-np.diff(curve)[0]/(2*step)]
    expected=I*beta*damp*np.array([-1,np.tan(angle),-1,0])
    np.testing.assert_allclose(actual(True),expected,atol=1e-10)
    np.testing.assert_allclose(actual(False),expected,atol=1e-10)
    return {"source_rms_b":width,"source_visibility_factor":damp,
            "force_odd_eta_tilt_coil_b_and_tied_flux":expected,
            "released_source_odd_initial_acceleration":expected[2]/M,
            "odd_work_on_matter_per_deta_by_support_and_flux_feedback":[-expected[0],expected[2]]}


def run(cfg):
    cargo=json.loads((HERE/cfg["registered_cargo"]).read_text(encoding="utf8"))
    field=json.loads((HERE/cfg["registered_field"]).read_text(encoding="utf8"))
    frame=json.loads((HERE/cfg["support_geometry"]).read_text(encoding="utf8"))
    sx=frame["equilibrium_bond"]*frame["axis_stretches"][0]
    q=cargo["charge"]
    a=cargo["ring_bare_hop"]*np.exp(-q**2*np.array(cargo["link_variance"][:2])/2)
    g,I,cal,parts,edge_current=fit(a,cfg["bias"],cfg["static_flux_step"])
    params=(np.array(cargo["shape"]),np.array(field["gamma"]),np.array(field["electric_coefficients"]),
            q,np.array(cargo["half_center_hessian_diagonal"]),g,I,parts,edge_current,cfg["write_duration"],
            cargo["ring_bare_hop"],np.array(cargo["corner_transport_bare"]))
    return {"static_calibration":cal,"directional_readouts":[modes(w,*params) for w in cfg["test_windings"]],
            "mechanics":mount(cfg,a,g,I,cfg["bias"],sx)}


def convert(x):
    if isinstance(x,dict):
        return {k:convert(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):
        return [convert(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return float(f"{x:.13g}")
    return x


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    if a is None:
        return b is None
    return abs(a-b)<2e-12*max(1e-7,abs(a))+3e-15


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=convert(run(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    dest=HERE/"results.json"
    if args.check:
        assert compare(values,json.loads(dest.read_text(encoding="utf8")))
        print("3603 OK")
    else:
        dest.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
