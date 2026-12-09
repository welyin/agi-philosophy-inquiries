"""Shared compact links with physical charged four-site rings and no bare plaquette potential."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def one_ring(phases, hopping):
    matrix = np.zeros((4,4),complex)
    for j,a in enumerate(phases):
        matrix[(j+1)%4,j] = -hopping*np.exp(1j*a)
    return matrix+matrix.conj().T


def root_dressings():
    contributions = []
    variances = []
    for start in range(4):
        for direction in (-1,1):
            rows = [np.zeros(4)]
            for step in range(3):
                source = (start+direction*step)%4
                edge = source if direction==1 else (source-1)%4
                row = rows[-1].copy()
                row[edge] += direction
                rows.append(row)
            rows = np.array(rows)
            contributions.append(rows.mean(axis=0))
            variances.append(rows.var(axis=0).sum())
    np.testing.assert_allclose(np.sum(contributions,axis=0),0.)
    np.testing.assert_allclose(variances,np.full(8,5/8))
    return float(np.mean(variances))


def static_flux_test(t,seed):
    rng = np.random.default_rng(seed)
    largest = 0.
    for _ in range(15):
        phases = rng.uniform(-np.pi,np.pi,4)
        flux = np.angle(np.exp(1j*phases.sum()))
        diag = np.linalg.eigvalsh(one_ring(phases,t))
        largest = max(largest,abs(diag[0]+2*t*np.cos(flux/4)))
        # Pauli filling is a real physical choice: at half filling the minimum shifts.
    e0=np.linalg.eigvalsh(one_ring([0.]*4,t))
    epi=np.linalg.eigvalsh(one_ring([np.pi,0,0,0],t))
    assert largest<1e-12 and epi[:2].sum()<e0[:2].sum()
    return {"one_particle_at_zero_and_pi":[float(e0[0]),float(epi[0])],
            "two_particles_at_zero_and_pi":[float(e0[:2].sum()),float(epi[:2].sum())]}


def exact_face_kernel(s, q, t, xy):
    # Independent finite-q Kubo check: an axial x link on the lower and upper edge.
    # Use fixed Fourier eigenstates, avoiding arbitrary choices in degenerate subspaces.
    phases = np.array([1.,0.,-np.exp(1j*(0 if xy else q)),0.])
    v = np.zeros((4,4),complex)
    for j,b in enumerate(phases):
        v[(j+1)%4,j] += -1j*t*b
        v[j,(j+1)%4] += 1j*t*b
    ground = np.full(4,.5)
    modes = np.exp(1j*np.pi*np.outer(np.arange(4),np.arange(4))/2)/2
    amps = (modes.conj().T@v@ground)[1:]
    gaps = np.array([2*t,4*t,2*t])
    return t-np.sum(2*gaps*abs(amps)**2/(gaps**2-s))


def photon(q,t,k,u):
    def inverse(s):
        b=np.sin(q/2)**2
        return k*(2*t-4*t**3*(2-b)/(4*t*t-s)-8*t**3*b/(16*t*t-s))-s/u
    def derivative(s):
        b=np.sin(q/2)**2
        return 1/u+k*(4*t**3*(2-b)/(4*t*t-s)**2+8*t**3*b/(16*t*t-s)**2)
    lo,hi=0.,(2*t)**2*(1-1e-6)
    assert inverse(lo)>0 and inverse(hi)<0
    for _ in range(54):
        mid=(lo+hi)/2
        if inverse(mid)>0:
            lo=mid
        else:
            hi=mid
    s=(lo+hi)/2
    omega=np.sqrt(s)
    np.testing.assert_allclose((exact_face_kernel(s,q,t,True)+exact_face_kernel(s,q,t,False))*k,
                               s/u,atol=2e-11)
    return {"omega":omega,"link_line_weight":1/(2*omega*derivative(s))}


def compute():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    t=cfg["ring_hop"]
    tw,rw=json.loads((HERE/cfg["mobile_hopping"]).read_bytes())["calibrated_hopping_and_wilson"]
    f=cfg["mobile_wilson_flavors_in_comparison_bound"]
    costdef=2*t*(1-np.cos(cfg["bad_flux_threshold"]/4))
    output={"ring_flux":static_flux_test(t,cfg["random_background_seed"]),
            "summed_dressing_variance_per_ring":root_dressings(),"cases":{}}
    for k in cfg["copies_per_face"]:
        assert k%8==0
        u=t/k**.5
        variance=np.sqrt(u/(8*k*t))
        delta=t*(-np.expm1(-2*variance))/2+u/(8*k*variance)+5*u/16
        mobile_delta=delta+2*f*max(tw,rw)/k
        loose=np.sqrt(u*t/(2*k))+5*u/16
        assert delta<=loose
        eps=1/u+k/(2*t)
        out={"u":u,"trial_phase_variance":variance,"energy_excess_bound_per_ring":delta,
             "large_flux_fraction_bound":min(1.,delta/costdef),
             "with_mobile_Wilson_flavors_bound":min(1.,mobile_delta/costdef),
             "two_face_bright_probability_lower_with_mobile":max(0.,1-16*mobile_delta/t),
             "monopole_fraction_upper_with_mobile":min(1.,mobile_delta/(2*t*(1-np.cos(np.pi/12)))),
             "per_face_magnetic_stiffness":k*t/8,"electric_soft_coefficient":eps,
             "bare_to_induced_electric_ratio":2*t/(u*k),
             "harmonic_c":np.sqrt(k*t/(8*eps))}
        out["axial_harmonic_poles_at_q_over_pi"]={str(q):photon(np.pi*q,t,k,u)
                                                for q in cfg["optical_holdout_q_over_pi"]}
        output["cases"][str(k)]=out
    return output


def compare(a,b):
    for key in a:
        if isinstance(a[key],dict):
            compare(a[key],b[key])
        else:
            np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=3e-13)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    values=compute()
    target=HERE/"results.json"
    if cli.parse_args().check:
        compare(values,json.loads(target.read_bytes()))
        print("3281 compact trial, flux fraction, occupation and optical response checked")
    else:
        target.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
