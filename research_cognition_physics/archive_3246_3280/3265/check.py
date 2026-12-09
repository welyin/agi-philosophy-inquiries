"""On-shell polarized Wilson-fermion Compton and pair recombination, at tree order."""
import argparse
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
I2, I4 = np.eye(2), np.eye(4)
X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1j], [1j, 0.]])
Z = np.diag([1., -1.])
ALPHA = [np.kron(X,s) for s in (X,Y,Z)]
BETA = np.kron(Z,I2)
PSEUDO = -np.kron(Y,I2)


def bands(m,t,r,k):
    mass = m+r*(1-np.cos(k))
    momentum = t*np.sin(k)
    energy = np.hypot(mass,momentum)
    a = np.sqrt((energy+mass)/(2*energy))
    b = momentum/(2*energy*a)
    frame = np.block([[-b*Z, a*I2], [a*I2, b*Z]])
    h = momentum*ALPHA[2]+mass*BETA
    np.testing.assert_allclose(h @ frame, frame*np.array([-energy,-energy,energy,energy]),atol=1e-13)
    return energy,frame


def apply_links(mask,blocks):
    out = {}
    for dest, source, mat in blocks:
        for a,b in np.argwhere(abs(mat)>1e-14):
            i,j = 4*dest+int(a),4*source+int(b)
            if not mask & (1<<j):
                continue
            removed = mask^(1<<j)
            if removed & (1<<i):
                continue
            new = removed|(1<<i)
            sign = (-1)**((mask&((1<<j)-1)).bit_count()+(removed&((1<<i)-1)).bit_count())
            out[new] = out.get(new,0j)+sign*mat[a,b]
    return out


def fock_born(m,t,r,q,omega):
    frames = [bands(m,t,r,k) for k in (-q,0,q)]
    energies = np.concatenate([np.array([-e,-e,e,e]) for e,_ in frames])
    sea = sum(3<<(4*j) for j in range(3))
    vertices = [[(j+1,j,frames[j+1][1].conj().T @ (t*ALPHA[i]) @ frames[j][1])
                 for j in range(2)] for i in range(2)]
    contact = [(2,0,frames[2][1].conj().T @ (r*BETA) @ frames[0][1])]
    def energy(mask):
        return sum(val for i,val in enumerate(energies) if mask&(1<<i))
    full=np.zeros((2,2,2,2),complex)
    for i,j,s in np.ndindex(2,2,2):
        initial = sea|(1<<(2+s))
        finals = [sea|(1<<(10+f)) for f in range(2)]
        if i==j:
            acted=apply_links(initial,contact)
            full[j,i,:,s]=[acted.get(f,0) for f in finals]
        for a,b,photon in [(i,j,omega),(j,i,-omega)]:
            for mid,v in apply_links(initial,vertices[a]).items():
                denominator=energy(initial)+photon-energy(mid)
                assert abs(denominator)>1e-9
                acted=apply_links(mid,vertices[b])
                full[j,i,:,s] += np.array([acted.get(f,0) for f in finals])*v/denominator
    return full


def backscatter(m,t,r,q,c):
    omega=2*c*np.sin(q/2)
    energy,initial=bands(m,t,r,-q)
    _,final=bands(m,t,r,q)
    initial,final=initial[:,2:],final[:,2:]
    bare=[]
    for sign in (1,-1):
        bare.append(np.linalg.inv((energy+sign*omega)*I4-m*BETA))
    tensor=np.zeros((2,2,2,2),complex)
    for i,j in np.ndindex(2,2):
        op=t*t*(ALPHA[j]@bare[0]@ALPHA[i]+ALPHA[i]@bare[1]@ALPHA[j])
        if i==j:
            op+=r*BETA
        tensor[j,i]=final.conj().T@op@initial
    np.testing.assert_allclose(tensor,fock_born(m,t,r,q,omega),atol=3e-12)
    d=tensor[0,0,0,0].real
    b=tensor[1,0,0,0].imag
    contact=2*omega*np.sin(q)*(final.conj().T@PSEUDO@initial)
    slope=-2*omega*t*np.sin(q)**2/energy
    np.testing.assert_allclose(contact,1j*slope*Z,atol=2e-13)
    np.testing.assert_allclose(tensor[0,0],d*I2,atol=2e-13)
    np.testing.assert_allclose(tensor[1,0],1j*b*Z,atol=2e-13)
    return {"q":q, "omega":omega,"electron_energy":energy,"D":d,"B":b,"S":slope,
            "distance_to_virtual_pole":min(abs(energy+x*omega+y*m) for x in [1,-1] for y in [1,-1]),
            "d_lambda_per_d_ratio":d/slope}


def run(p):
    sample=json.loads((BASE/p["from_material"]).read_text(encoding="utf8"))
    m=sample["mass_rest_gap_half"]
    momenta=np.array(sample["calibration_k_z"])
    w=1-np.cos(momenta)
    lin,quad=np.linalg.solve(np.stack([2*w,w*w],axis=1),np.square(sample["calibration_positive_band_energies"])-m*m)
    r=(-m+np.sqrt(m*m+4*(lin+quad)))/2
    t=np.sqrt(lin-m*r)
    length=sample["box_cells"]
    c=sample["photon_speed"]
    def port(j):
        return backscatter(m,t,r,2*np.pi*j/length,c)
    a,b=port(p["calibration_mode"]),port(p["holdout_mode"])
    measurement=p["signed_calibration_ratio"]
    delta=p["absolute_ratio_width"]
    couplings=[(a["D"]*v-a["B"])/a["S"] for v in [measurement,measurement-delta,measurement+delta]]
    pair_q=2*np.pi*sample["photon_z_mode"]/length
    eq,_=bands(m,t,r,pair_q)
    pair_min=2*t**3*np.sin(pair_q)/eq**2
    prefactor=sample["field_charge_squared_times_electric_stiffness"]/(2*m*length**3)
    def predictions(lam):
        btot=b["B"]+lam*b["S"]
        ket=np.array([b["D"],1j*btot])
        projections=[abs(np.vdot(np.array([1,1j*k])/np.sqrt(2),ket))**2 for k in (1,-1)]
        h=(projections[0]-projections[1])/(2*abs(ket[0])**2)
        np.testing.assert_allclose(h,btot/b["D"])
        pair=pair_min+2*lam*m*np.sin(pair_q)
        return {"lambda":lam,"holdout_signed_ratio":h, "holdout_plus_fraction":projections[0]/sum(projections),
                "pair_signed_kernel":pair,"pair_strength_over_minimal":(pair/pair_min)**2,
                "pair_two_mode_matrix_element_norm":2*abs(pair)*prefactor}
    return {"calibration":a,"holdout":b,"soft_mode_1":port(1),"pair_q":pair_q,
            "central":predictions(couplings[0]),"lambda_lower":predictions(min(couplings)),
            "lambda_upper":predictions(max(couplings)),"minimal_only":predictions(0.)}


def equal(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            equal(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-11,atol=1e-15)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    read=cli.parse_args()
    output=run(json.loads((BASE/"inputs.json").read_text(encoding="utf8")))
    results=BASE/"results.json"
    if read.check:
        equal(output,json.loads(results.read_text(encoding="utf8")))
        print("3265 main OK")
    else:
        results.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
