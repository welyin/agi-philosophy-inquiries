"""Positive-norm charged oscillators from one coherent four-link output per B site."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
OLD = json.loads((HERE/P["parent_four_bonds"]).read_text(encoding="utf8"))
FIELDS = json.loads((HERE/P["fermion_magnetic_and_metric"]).read_text(encoding="utf8"))["0.16"]["30"]
PI = json.loads((HERE/P["pi_pattern"]).read_text(encoding="utf8"))
STEPS = np.vstack([np.zeros(3), np.eye(3)])
F = np.eye(3)
F[0,1] = P["shear"]
BONDS = (STEPS-.25) @ F.T
I2 = np.eye(2, dtype=complex)
SIG = np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)
NORMAL = np.array(P["lab_direction"],float)
NORMAL /= np.linalg.norm(NORMAL)


def adj(x):
    return x.conj().swapaxes(-1,-2)


def material():
    d0 = np.linalg.norm(STEPS-.25,axis=1)
    length = np.linalg.norm(BONDS,axis=1)
    kappa = OLD["kappa_reference"]
    weights = OLD["bare_reference_t_beta"]*np.sinh(kappa*d0)
    angle = OLD["spin_angles_at_reference"]*(length/d0)
    spin = np.cos(angle)[:,None,None]*I2
    spin[1:] += 1j*np.sin(angle[1:])[:,None,None]*SIG
    onsite_load = np.sum(weights*(1/np.tanh(kappa*length)-1/np.tanh(kappa*d0)))
    ratio = OLD["contact_amplitude_ratio_A_over_B"]
    onsite = OLD["onsites_reference"] + onsite_load*np.array([ratio,1/ratio])
    return (weights/np.sinh(kappa*length))[:,None,None]*spin, onsite


T, SITE = material()
M = abs(SITE[1]-SITE[0])/2


def mesh(n, offset=.5):
    axis = (np.arange(n)+offset)*2*np.pi/n
    return np.array(np.meshgrid(axis,axis,axis,indexing="ij")).reshape(3,-1).T


def terms(k):
    return np.exp(-1j*k@STEPS.T)[:,:,None,None]*T


def h4(b,center=False):
    h = np.zeros((*b.shape[:-2],4,4),complex)
    h[...,2:,:2] = b
    h[...,:2,2:] = adj(b)
    if center:
        h[...,:2,:2] = SITE[0]*I2
        h[...,2:,2:] = SITE[1]*I2
    return h


def electric(mesh_size, mass_ratio, frequencies):
    t = terms(mesh(mesh_size))
    b = t.sum(axis=1)
    lam, basis = np.linalg.eigh(adj(b)@b)
    w = np.sqrt((mass_ratio*M)**2+lam)
    pair = w[:,:,None]+w[:,None,:]
    den = 2*np.sqrt(w[:,:,None]*w[:,None,:])
    en, spin = np.linalg.eigh(h4(b,True))
    gap = en[:,None,2:]-en[:,:2,None]
    vb, vf = [], []
    for direction in [*BONDS.T,np.ones(4)]:
        j = 1j*np.einsum("klab,l->kab",t,direction)
        db = adj(j)@b+adj(b)@j
        vb.append(adj(basis)@db@basis/den)
        vf.append(adj(spin[:,:,:2])@h4(j)@spin[:,:,2:])
    def response(v, gap, freq):
        assert gap.min()>freq
        flat = (np.array(v)/np.sqrt(gap*(gap**2-freq**2))).reshape(len(v),-1)
        return 2*(flat.conj()@flat.T).real/len(t)
    return [(response(vb,pair,freq),response(vf,gap,freq)) for freq in frequencies]


def modes(electric,magnetic,normal):
    inv=np.linalg.inv(np.linalg.cholesky(electric))
    cross=np.cross(normal,np.eye(3)).T
    val,vec=np.linalg.eigh(inv@cross.T@magnetic@cross@inv.T)
    assert abs(val[0])<2e-14 and min(val[1:])>0
    polar=(inv.T@vec[:,1:]).T
    polar/=np.linalg.norm(polar,axis=1)[:,None]
    for row in polar:
        if row[np.argmax(abs(row))]<0:
            row*=-1
    assert np.max(abs(polar@electric@normal))<1e-12
    return dict(phase_velocities=np.sqrt(val[1:]).tolist(),electric_polarizations=polar.tolist())


def static_test():
    n=P["arbitrary_flux_test_side"]
    coords=list(itertools.product(range(n),repeat=3))
    ix={coord:j for j,coord in enumerate(coords)}
    def energies(amplitude):
        b=np.zeros((2*n**3,2*n**3),complex)
        for i,coord in enumerate(coords):
            for j,step in enumerate(STEPS):
                s=ix[tuple((np.array(coord)-step)%n)]
                phase=amplitude*np.cos((i+1)*(j+1)*np.sqrt(3))
                b[2*i:2*i+2,2*s:2*s+2]+=np.exp(1j*phase)*T[j]
        band_matrix=np.block([[np.eye(len(b))*SITE[0],adj(b)],[b,np.eye(len(b))*SITE[1]]])
        ferm=np.linalg.eigvalsh(band_matrix)[:len(b)].sum()
        bos=np.sqrt(np.linalg.eigvalsh(adj(b)@b)+M*M).sum()
        return np.array([ferm,bos])/n**3
    a,b=energies(0.),energies(.9)
    change=b-a
    assert abs(change.sum())<1e-13
    out=next(row for row in PI["backgrounds"] if row["shear"]==P["shear"])["torus"][-1]
    return dict(arbitrary_finite_flux_changes_F_and_B=change.tolist(),
                pi_minus_zero_F=out["pi_minus_zero"],
                pi_minus_zero_one_boson=0.,pi_minus_zero_two_bosons=-out["pi_minus_zero"],
                pi_minus_zero_two_boson_infinite_interval=[-x for x in out["thermodynamic_difference_interval"][::-1]])


def junction_gate(levels):
    annih=np.diag(np.sqrt(np.arange(1,levels)),1)
    q=(annih+annih.T)/np.sqrt(2)
    p=(annih-annih.T)/(1j*np.sqrt(2))
    def unitary(h,area):
        val,vec=np.linalg.eigh(h)
        return (vec*np.exp(-1j*area*val))@adj(vec)
    initial=np.zeros(levels,complex)
    initial[0],initial[1]=1/np.sqrt(2),1j/np.sqrt(2)
    errors=[]
    for y in P["receiver_gate"]["summed_quadrature_tests"]:
        a,b=P["receiver_gate"]["pulse_areas"]
        uq=unitary(q,b*y)
        up=unitary(p,a*y)
        final=uq@up@adj(uq)@adj(up)@initial
        errors.append(float(np.linalg.norm(final-np.exp(-1j*a*b*y*y)*initial)))
    return dict(levels=levels,max_closed_receiver_state_and_phase_error=max(errors))


def link_stability(n):
    # q is the modulation of four independent actual link phases anchored at B_n.
    k=mesh(n,0.)
    t=terms(k)
    en,spin=np.linalg.eigh(h4(t.sum(axis=1),True))
    occupied=spin[:,:,:2]
    p=occupied@adj(occupied)
    contact=np.array([np.einsum("kab,kba->k",p,-h4(t[:,l])).real.mean() for l in range(4)])
    ids=np.arange(n**3).reshape((n,n,n))
    minimum=np.inf
    maximum=0.
    worst_ward=0.
    weakest=None
    for shift in itertools.product(range(n),repeat=3):
        q=2*np.pi*np.array(shift)/n
        plus=np.roll(ids,tuple(-a for a in shift),axis=(0,1,2)).ravel()
        target=spin[plus,:,2:]
        den=en[plus,None,2:]-en[:,:2,None]
        matrix=[]
        for l in range(4):
            vertex=h4(1j*t[:,l])
            # The down-left derivative uses the incoming k; its reverse uses k+q.
            vertex[:,:2,2:]=adj(1j*t[plus,l])
            matrix.append((adj(target)@vertex@occupied)/np.sqrt(den.swapaxes(1,2)))
        v=np.array(matrix).reshape(4,-1)
        # Two time orders are equal after TR and exchange k -> -k-q.
        kf=np.diag(contact)-2*(v.conj()@v.T)/len(k)
        if not any(shift):
            flat=np.linalg.svd(np.ones((4,1)),full_matrices=True)[0][:,1:]
            zero_twists=np.linalg.eigvalsh(-adj(flat)@kf@flat)
            continue
        ward=np.stack([np.ones(4),np.exp(-1j*STEPS@q)],axis=1)
        worst_ward=max(worst_ward,float(np.linalg.norm(kf@ward)))
        physical=np.linalg.svd(ward,full_matrices=True)[0][:,2:]
        curv=np.linalg.eigvalsh(-adj(physical)@kf@physical)
        magnitude=4*np.sum(np.sin(q/2)**2)
        if curv[0]/magnitude<minimum-1e-12:
            minimum=float(curv[0]/magnitude)
            weakest=list(shift)
        maximum=max(maximum,float(curv[1]/magnitude))
    assert worst_ward<3e-12
    return dict(side=n,nonzero_wavevectors=n**3-1,weakest_shift_in_grid_units=weakest,
                physical_curvatures_over_lattice_q2_range=[minimum,maximum],max_Gauss_residual=worst_ward,
                flat_torus_twist_curvatures_zero_q=zero_twists.tolist())


def run():
    mag=-np.array(FIELDS["magnetic"])
    g=np.array(FIELDS["cone_squared_speeds"])
    l=np.linalg.inv(np.linalg.cholesky(g))
    all_e={}
    for n in P["response_meshes"]:
        vals=electric(n,1.,P["ac_frequencies"])
        all_e[str(n)]={str(freq):dict(boson=eb.tolist(),fermion=ef.tolist()) for freq,(eb,ef) in zip(P["ac_frequencies"],vals)}
    eb,ef=(np.array(all_e[str(P["response_meshes"][-1])]["0"][key]) for key in ["boson","fermion"])
    np.testing.assert_allclose(ef[:3,:3],FIELDS["electric"],atol=2e-10)
    assert np.max(abs(eb[3]))<1e-14
    total=(ef+2*eb)[:3,:3]
    local=total-np.outer(ef[:3,3],ef[3,:3])/ef[3,3]
    roots=np.linalg.eigvalsh(l@total@l.T)
    # Equal-shape test that is linear in independent nonnegative numbers of copies.
    def witness(e):
        return [e[i,i]/g[i,i]-e[2,2]/g[2,2] for i in (0,1)]
    mass_scan={}
    at_origin=terms(np.zeros((1,3))).sum(axis=1)[0]
    sstar=np.sqrt(np.trace(adj(at_origin)@at_origin).real/2)
    for ratio in P["boson_mass_ratios"]:
        e,_=electric(18,ratio,[0])[0]
        mass_scan[str(ratio)]=dict(electric_shape_witness=witness(e),
                                 cone_speed_over_fermion=np.hypot(M,sstar)/np.hypot(M*ratio,sstar))
    def directions(e):
        return {name:modes(e,mag,d) for name,d in [("oblique",NORMAL),("x",np.eye(3)[0]),("z",np.eye(3)[2])]}
    local_roots=np.linalg.eigvalsh(l@local@l.T)
    local_F=local-2*eb[:3,:3]
    zero_en,states=np.linalg.eigh(h4(terms(mesh(30)).sum(axis=1),True))
    weights=(abs(states[:,:,:2])**2).sum(axis=(0,2))/len(zero_en)
    return dict(mass=M,static=static_test(),electric_by_mesh_and_frequency=all_e,
                receiver_gate=[junction_gate(n) for n in P["receiver_gate"]["fock_levels"]],
                excess_boson_magnetic=mag.tolist(),two_boson_total_electric=total.tolist(),
                two_boson_electric_to_matter_generalized_roots=roots.tolist(),
                best_possible_relative_squared_speed_error_with_free_magnetic=(roots[-1]-roots[0])/(roots[-1]+roots[0]),
                linear_shape_witness_fermion=witness(ef),linear_shape_witness_boson=witness(eb),
                masses=mass_scan,two_boson_field_modes=directions(total),matter_oblique_speed=math.sqrt(NORMAL@g@NORMAL),
                reference_fermion_site_occupancies=[sum(weights[:2]),sum(weights[2:])],
                local_Gauss=dict(electric=local.tolist(),relative_voltage_gram=ef[3].tolist(),
                                 field_modes=directions(local), roots=local_roots.tolist(),
                                 best_relative_squared_speed_error=(local_roots[-1]-local_roots[0])/(local_roots[-1]+local_roots[0]),
                                 linear_shape_witness_fermion=witness(local_F)),
                finite_box= [link_stability(n) for n in P["finite_periodic_link_meshes"]])


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b): compare(u,v)
    else:
        assert math.isclose(a,b,rel_tol=3e-7,abs_tol=3e-9),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=run()
    path=HERE/"results.json"
    if args.check:
        compare(json.loads(path.read_text(encoding="utf8")),output)
        print("3383 OK")
    else:
        path.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")
