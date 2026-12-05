"""Two moving bodies on reciprocal momentum pairs; calibrated and rippled windings."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())
A,B=math.sqrt(2/3),math.sqrt(1/3)
T=2*math.pi/math.sqrt(8/3)


def close(x,y,tol=8e-12):
    np.testing.assert_allclose(x,y,rtol=tol,atol=tol)


def texture(x, ripple):
    return np.exp(1j*(x+ripple*np.sin(3*x)**3))


def basis_model(eps,time,cutoff,ripple=0,mirrored=False):
    n=np.arange(-cutoff,cutoff+1)
    d=len(n)
    x=np.arange(1024)*2*math.pi/1024
    f=texture(x,ripple)
    if mirrored: f=f.conj()
    coeff=np.fft.fft(f)/len(f)
    field=coeff[(n[:,None]-n[None,:])%len(f)]
    kinetic=np.diag(eps*n**2)
    h=np.block([[kinetic+B**2*np.eye(d),-A*B*field.conj().T],
                [-A*B*field,kinetic+A**2*np.eye(d)]])
    vals,vec=np.linalg.eigh(h)
    incols=np.eye(2*d)[:,[cutoff,cutoff+d]]
    end=(vec*np.exp(-1j*time*vals)) @ (vec.conj().T @ incols)
    in_pure=np.array([A,B])
    close(incols.T@h@incols,np.diag([B*B,A*A]))
    details={}
    for label,rho in (("pure",np.outer(in_pure,in_pure)),("dephased",np.diag(in_pure**2))):
        full=end @ rho @ end.conj().T
        reduced=full[:d,:d]+full[d:,d:]
        pop=np.real(np.diag(reduced))
        close(sum(pop),1)
        load=4/9
        ke=float(np.dot(pop,eps*n**2))
        interaction=float(np.trace(h@full).real)-ke
        close(interaction+ke,load)
        moment=np.diag(reduced,1).sum()
        if ripple==0:
            close(np.diag(reduced,2),0)
        centers=np.arange(3)*2*math.pi/3
        bins=np.ones(3)/3
        for k in range(1,d):
            bins+=2*np.sin(k*np.pi/3)/(np.pi*k)*np.real(np.diag(reduced,k).sum()*np.exp(-1j*k*centers))
        close(sum(bins),1)
        # Directly reconstruct both body positions. Neither single station sees the fringe.
        points=np.arange(33)*2*np.pi/33
        z=np.exp(1j*(points[None,:]-points[:,None])[:,:,None]*n)
        pos=np.einsum("ijm,mn,ijn->ij",z,reduced,z.conj()).real/(33**2)
        if 2*cutoff < 33:
            close(pos.sum(axis=0),np.ones(33)/33)
            close(pos.sum(axis=1),np.ones(33)/33)
            close(np.sum(pos*np.exp(1j*(points[None,:]-points[:,None]))),moment)
        details[label]={"hist_minus_zero_plus":pop[cutoff-1:cutoff+2].tolist(),
               "receiver_momentum":float(n@pop),"source_momentum":float((-n)@pop),
               "kinetic":ke,"on_off_work":[load,-interaction],"minus_two":float(pop[cutoff-2]),
               "phase_moment":[float(moment.real),float(moment.imag)],
               "relative_position_bins":bins.tolist()}
    return details


def run():
    phi=[0,2*np.pi/3,4*np.pi/3]
    triples=[]
    for mod in (0,1):
        for s in (1,-1):
            rays=[np.array([A,B*texture(s*x,mod)]) for x in phi]
            projectors=[np.outer(u,u.conj()) for u in rays]
            product=np.trace(projectors[0]@projectors[1]@projectors[2])
            rev=np.trace(projectors[0]@projectors[2]@projectors[1])
            close(product,1j*s/(3*math.sqrt(3)))
            close(rev,product.conj())
            close([np.trace(projectors[i]@projectors[(i+1)%3]) for i in range(3)],[1/3]*3)
            triples.append(float(product.imag))
    short=.5
    coefficient_lower=3/8-(63/256)/6
    remainder=np.sinh(A*B*short)-A*B*short
    data={}
    for mass in CFG["receiver_masses"]:
        eps=CFG["mass_unit"]*(1/CFG["source_mass"]+1/mass)
        expected=basis_model(eps,T,4)
        reverse=basis_model(eps,T,4,mirrored=True)
        for prep in expected:
            close(expected[prep]["hist_minus_zero_plus"],reverse[prep]["hist_minus_zero_plus"][::-1])
            close(expected[prep]["minus_two"],0)
        for key in ("hist_minus_zero_plus","receiver_momentum","kinetic","on_off_work"):
            close(expected["pure"][key],expected["dephased"][key])
        close(expected["dephased"]["relative_position_bins"],np.ones(3)/3)
        coarse=basis_model(eps,short,16,ripple=1)
        fine=basis_model(eps,short,26,ripple=1)
        resolved=fine["pure"]["minus_two"]
        det=4*eps+(A*A-B*B)
        first=A*B*short*coefficient_lower*abs(np.sinc(det*short/(2*np.pi)))
        lower=A*A*max(0.,first-remainder)**2
        assert resolved>lower>0
        assert abs(coarse["pure"]["minus_two"]-resolved)<2e-8
        data[str(round(eps,4))]={"pure_and_dephased_original_at_old_time":expected,
            "modulated_short_pulse_minus_two_lower":lower,"finite_grid_check_minus_two":resolved}
    def clean(obj):
        if isinstance(obj,dict):return {k:clean(v) for k,v in obj.items()}
        if isinstance(obj,list):return [clean(v) for v in obj]
        if isinstance(obj,(float,np.floating)):return round(float(obj),10) or 0.
        return obj
    return clean({"ordered_imag_plain_plus_minus_then_rippled":triples,
        "three_independent_roots_rate":(3/8)**3,"pulse_for_sideband_gap_t_over_hbar":short,
        "strict_abs_c_minus_one_lower":coefficient_lower,"dyson_odd_remainder_bound":remainder,
        "models_by_recoil_energy_over_gap":data})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    out=(json.dumps(run(),indent=2)+"\n").encode()
    p=HERE/"independent_results.json"
    if ap.parse_args().check:
        if p.read_bytes().replace(b"\r\n",b"\n")!=out:raise SystemExit("two-body result differs")
    else:p.write_bytes(out)
    print("2061 two-body texture",hashlib.sha256(out).hexdigest()[:12])
