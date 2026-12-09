"""Use real on-site legs and complex ground hopping; integrate actual conjugate force."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
KNOBS = json.loads((HERE / CFG["original_clock"]).read_bytes())
STOCK = json.loads((HERE / CFG["original_material"]).read_bytes())
COUNT = np.array(STOCK["central_counts"])
OUTER = np.arcsin(STOCK["synthetic_outer_X"])/(2*STOCK["dt_outer_ramsey"])
WEAK = OUTER*(COUNT[1:]+COUNT[:-1])/(COUNT[0]+COUNT[1])
HOPS = [1, math.sqrt(1.5), math.sqrt(1.5), 1]
Q = CFG["mode"]*2*math.pi/CFG["length"]
CHI = np.array(CFG["phase_probe"])
T = KNOBS["proper_exposure"]
BETAS = KNOBS["hot_cold_inverse_temperatures"]
SCENARIOS = {
    "shared": (CHI*0, 0., 0.),
    "unknown_common": (CHI, 0., 0.),
    "mobile_zero": (CHI*0, CFG["excited_horizontal_leak_example"], 0.),
    "mobile_unknown": (CHI, CFG["excited_horizontal_leak_example"], 0.),
    "separate_legs": (CHI, 0., CFG["differential_leg_phase_radians_per_column"]),
}


def operator(strain, spin, controls, p_index):
    chi, leak, extra = controls
    p = p_index*2*math.pi/CFG["length"]
    mass = CFG["support_mass"]
    bare = np.array([((p-Q)**2-p*p)/(2*mass),
                     ((p+Q)**2-p*p)/(2*mass)+CFG["initial_g2_energy"],
                     CFG["excitation_detuning"]])
    slope = Q*CFG["site_spacing"]
    phases = np.array([slope*(1+strain), -slope*(1+strain)+extra])
    h = np.diag(np.tile(bare,15)).astype(complex)
    dh = np.zeros_like(h)
    frame = np.ones((15,3),complex)
    for v in range(15):
        m = v%5-2
        frame[v] = [np.exp(-1j*phases[0]*m),np.exp(-1j*phases[1]*m),np.exp(1j*chi[v])]
        for leg,b in enumerate(CFG["leg_half_gaps"]):
            h[3*v+leg,3*v+2] = h[3*v+2,3*v+leg] = b
        if m<2:
            for leg,sgn in enumerate([1,-1]):
                carry = HOPS[m+2]+(1j*spin*sgn*WEAK[m+2] if v//5 == 1 else 0.)
                g = carry*np.exp(1j*phases[leg])
                i,j=3*v+leg,3*(v+1)+leg
                h[j,i],h[i,j] = g,g.conjugate()
                der = 1j*sgn*slope*g
                dh[j,i],dh[i,j] = der,der.conjugate()
            i,j=3*v+2,3*(v+1)+2
            g = leak*np.exp(1j*(chi[v]-chi[v+1]))
            h[j,i],h[i,j] = g,g.conjugate()
        if v<10:
            for leg in [0,1]:
                i,j=3*v+leg,3*(v+5)+leg
                h[j,i]=h[i,j]=KNOBS["vertical_coupling"]/math.sqrt(2)
    return h,dh,bare,frame


def evolve(h):
    # One localized ground-1 excitation; final observable includes every source history.
    a = np.zeros(45,complex)
    a[3*7]=1
    for _ in range(8):
        term=a.copy()
        updated=a.copy()
        for n in range(1,26):
            term=(-1j*T/(8*n))*(h@term)
            updated+=term
        a=updated
    assert abs(np.linalg.norm(a)-1)<1e-13
    return a


def stats(strain,controls,p_index):
    spin_states=[]
    flow=[]
    quench=[]
    fixed_probe=[]
    for spin in [1,-1]:
        h,_,bare,frame=operator(strain,spin,controls,p_index)
        amps=evolve(h)
        physical=amps.reshape(15,3)*frame
        spin_states.append(physical.ravel())
        probs=abs(physical)**2
        flow.append([probs[:,1].sum(),probs[4::5,1].sum(),probs[:,2].sum()])
        # Turn all hopping, including both legs and real orbitals, off after T.
        bare_change = np.sum(probs@bare)-bare[0]
        work=np.sum(probs@bare)-np.vdot(amps,h@amps).real
        assert abs(bare_change-work)<2e-13
        # Decompose into the kinetic, optical and actual bare internal energy.
        p=p_index*2*math.pi/CFG["length"]
        kin=np.array([(p-Q)**2,(p+Q)**2,p*p])/(2*CFG["support_mass"])
        omega=Q*CFG["light_speed"]
        n1,n2=CFG["photon_occupancies_at_excited"]
        field=omega*np.array([n1+n2+1,n1+n2+1,n1+n2])
        inner=[0,CFG["initial_g2_energy"],omega+CFG["excitation_detuning"]]
        delta = probs.sum(axis=0)-[1,0,0]
        parts=[float(delta@kin),float(delta@field),float(delta@inner)]
        assert abs(sum(parts)-work)<4e-13
        quench.append([*parts,work])
        # Independent extra fixed-coherent-phase projection on (|g1>+|e>)/sqrt2,
        # summed over sites; requires a physical reference connecting the two recoil labels.
        fixed_probe.append(.5*np.linalg.norm(physical[:,0]+physical[:,2])**2)
    overlap=np.vdot(spin_states[1],spin_states[0])
    return dict(
        ground2_right_excited=np.mean(flow,axis=0).tolist(),
        quench_kinetic_light_internal_and_net_work=np.mean(quench,axis=0).tolist(),
        relative_surviving_old_spin_partner_coherence=[float(overlap.real),float(overlap.imag)],
        additional_fixed_external_ground1_excited_probe=float(np.mean(fixed_probe)))


def forces(strain,controls,p_index):
    pair=[]
    for s in [1,-1]:
        h,dh,_,_=operator(strain,s,controls,p_index)
        energy,v=np.linalg.eigh(h)
        force=np.sum(v.conj()*(dh@v), axis=0).real
        pair.append((energy,force))
    total, fixed, mass=[],[],[]
    for beta in BETAS:
        weights=np.array([np.exp(-beta*e) for e,_ in pair])
        z=weights.sum(axis=1)
        individual=np.array([w@f/n for w,(_,f),n in zip(weights,pair,z)])
        total.append(np.dot(z,individual)/z.sum())
        fixed.append(np.mean(individual))
        mass.append(z[0]/z.sum())
    return np.array(total+fixed),mass


def quadrature(controls,n):
    x,w=np.polynomial.legendre.leggauss(n)
    lo,hi=CFG["strain_endpoints"]
    half=(hi-lo)/2
    samples=[forces((hi+lo)/2+half*t,controls,CFG["support_momentum_index"])[0] for t in x]
    return half*(w@np.array(samples))


def calculate():
    common={}
    old=json.loads((HERE/"results.json").read_bytes())
    p=CFG["support_momentum_index"]
    for label, scenario in SCENARIOS.items():
        integrated=quadrature(scenario,8)
        higher=quadrature(scenario,12)
        assert np.max(abs(higher-integrated))<2e-13
        ends=[stats(u,scenario,p) for u in CFG["strain_endpoints"]]
        ref=old["classes"][label]
        np.testing.assert_allclose(integrated[:2],ref["reversible_isothermal_work_on_material"],rtol=0,atol=2e-13)
        for x,y in zip(ends,ref["strain_endpoints"]):
            np.testing.assert_allclose(x["ground2_right_excited"],[y["g2_all"],y["g2_right"],y["excited_all"]],
                                       rtol=0,atol=2e-13)
        common[label]=dict(finite_time_endpoints=ends,
                work_hot_cold_canonical_and_fixed_equal_spin=integrated.tolist(),
                hot_minus_cold_full=float(integrated[0]-integrated[1]),
                hot_minus_cold_fixed_equal_spin=float(integrated[2]-integrated[3]),
                canonical_spin_plus_weight_at_endpoints=[forces(u,scenario,p)[1] for u in CFG["strain_endpoints"]])
    for spin in [1,-1]:
        a=operator(.037,spin,SCENARIOS["shared"],p)
        b=operator(.037,spin,SCENARIOS["unknown_common"],p)
        assert np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1])
        # The ground X excited coherences transform in the original frame.
        wa, wb=a[3].ravel(),b[3].ravel()
        ua=a[0]*wa[:,None]*wa.conj()[None,:]
        ub=b[0]*wb[:,None]*wb.conj()[None,:]
        d=wb/wa
        assert np.linalg.norm(ub-ua*d[:,None]*d.conj()[None,:])<3e-14
    # A horizontal relay path has two neighbors. Each link amplitude <= l.
    # On this open five-site chain the sharp norm is sqrt(3)*l.
    e=CFG["max_operator_error_per_strain_endpoint"]
    hotcold=4*e+2*CFG["free_energy_difference_meter_error_per_isotherm"]
    threshold=hotcold/(4*math.sqrt(3))
    return dict(classes=common,work_error=hotcold,
                extra_mobile_hopping_to_contribute_at_most_one_old_error=threshold,
                note="The four-endpoint certificate bounds the omitted leakage effect on the contrast; independent calibration budgets still apply.")


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=1e-10,abs_tol=3e-12),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(result,json.loads(path.read_bytes()))
        print("PASS: independent leg gauge, full emission, thermal-force integration and recoil ledger")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")

