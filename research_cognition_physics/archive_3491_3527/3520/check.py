"""One positive-transfer apparatus: physical shear and flux of two connected spin relays."""
import argparse
import json
import math
import runpy
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())
relay=runpy.run_path(str(HERE/CFG["relay_fixture"]))["device"]


def assembly(masses,reverse):
    parts=[relay(m,CFG["relay_detuning"],0,0) for m in masses]
    a,b=parts[0][0],parts[1][0].copy()
    if reverse:
        for j in (3,6,9,12):
            b[0:2,2*j:2*j+2]*=-1
            b[2*j:2*j+2,0:2]*=-1
    n=len(a)
    A=np.block([[a,np.zeros_like(a)],[np.zeros_like(a),b]])
    link=CFG["root_link"]
    for spin in (0,1):
        A[spin,spin]+=link
        A[n+spin,n+spin]+=link
        A[spin,n+spin]=A[n+spin,spin]=-link
    pos=np.vstack((parts[0][2],parts[1][2]+[1,0,0]))
    # The two body-frame coordinate axes become the two principal axes of the physical shear.
    x=(pos[:,0]-pos[:,1])/math.sqrt(2)
    y=(pos[:,0]+pos[:,1])/math.sqrt(2)
    dx=x[:,None]-x
    dy=y[:,None]-y
    nonzero=(abs(A)>0)&(abs(dx)+abs(dy)>1e-9)
    assert np.max(abs(abs(dx[nonzero])-abs(dy[nonzero])))<1e-12
    slope=np.zeros_like(dx)
    slope[nonzero]=2*np.sign(dx[nonzero]*dy[nonzero])
    return A,x,y,slope,n


def matrices(data,u,B):
    A,x,y,slope,n=data
    ch,sh=math.cosh(u),math.sinh(u)
    x,y=ch*x-sh*y,ch*y-sh*x
    # magnetic derivative for row=destination, col=source; determinant-one deformation.
    area=(y[:,None]*x-x[:,None]*y)/2
    mat=A*np.exp(u*slope+1j*B*area)
    Au=slope*mat
    Ab=1j*area*mat
    quad=x*x-y*y
    assert np.max(abs((quad[:,None]-quad)*Au+8j*Ab))<1e-12
    return mat,Au,Ab,quad


def lines(data,u):
    A,Au,Ab,q=matrices(data,u,0.)
    values,states=np.linalg.eigh(A)
    assert values[0]>.5 and values[2]-values[0]>.1 and values[1]-values[0]<1e-10
    z=values[0]
    doublet=states[:,:2]
    initial=doublet@doublet[0,:].conj()
    initial/=np.linalg.norm(initial)
    e=np.log(values/z)
    div=np.ones_like(e)/z
    moving=abs(e)>1e-10
    div[moving]=e[moving]/(values[moving]-z)
    transfer_weight=np.ones_like(e)
    transfer_weight[moving]=np.expm1(e[moving])/e[moving]
    quadr=states.conj().T@(q*initial)
    stress=(states.conj().T@(Au@initial))*div
    # Difference of squared matrix elements for Q + i H_u and Q - i H_u is -4 Im(Q* H_u).
    mixed=np.imag(quadr.conj()*stress)
    weighted=np.dot(transfer_weight,mixed)/4
    direct=-(initial.conj()@Ab@initial).real/z
    assert abs(weighted-direct)<4e-12
    # On a bounded spectrum partial data have a direct Cauchy-Schwarz tail certificate.
    omitted=e>1.0
    tail_bound=np.max(transfer_weight[omitted])*np.linalg.norm(quadr[omitted])*np.linalg.norm(stress[omitted])/4
    low_only=np.dot(transfer_weight[~omitted],mixed[~omitted])/4
    assert abs(weighted-low_only)<=tail_bound+1e-12
    return {"mu_weighted":float(weighted),"mu_real_flux_operator":float(direct),
            "mu_unweighted_kick":float(mixed.sum()/4),"mu_lines_below_one":float(low_only),
            "omitted_absolute_bound":float(tail_bound),"maximum_transition_frequency":float(e[-1]),
            "probability_on_left_root":float(sum(abs(initial[:2])**2)),
            "probability_on_right_root":float(sum(abs(initial[data[-1]:data[-1]+2])**2)),
            "rest_energy":float(math.log(z))}


def signed_gap(data,u,b):
    a,*_=matrices(data,u,b)
    z,v=np.linalg.eigh(a)
    overlap=abs(v[0,:2])**2-abs(v[1,:2])**2
    assert np.max(overlap)>1e-5 and np.min(overlap)<-1e-5
    up=int(np.argmax(overlap))
    return float(np.log(z[up]/z[1-up]))


def transfer(data):
    a,*_=matrices(data,0,0)
    vals,v=np.linalg.eigh(a)
    n=data[-1]
    readouts=[]
    for time in (8.,16.):
        end=(v*np.exp(-1j*time*np.log(vals)))@v[:2,:].conj().T
        root=end[n:n+2]
        amp=np.trace(root)/2
        assert np.linalg.norm(root-amp*np.eye(2))<1e-11
        right=end[n:].conj().T@end[n:]
        all_right=np.trace(right).real/2
        assert np.linalg.norm(right-all_right*np.eye(2))<1e-11
        readouts.append({"time":time,"right_root_probability":float(abs(amp)**2),
                         "all_right_probability":float(all_right)})
    return readouts


def walk_certificate(data,u):
    a,au,ab,_=matrices(data,u,0.)
    v=np.linalg.eigvalsh(a)
    s=CFG["walk_scale"]
    degree=CFG["walk_degree"]
    lower,upper=1.,2*s-1.
    assert v[0]>lower and v[-1]<upper
    rho=1-lower/s
    z=1-v/s
    term=np.ones_like(v)
    energy=np.full_like(v,math.log(s))
    for k in range(1,degree+1):
        term*=z
        energy-=term/k
    remainder=rho**(degree+1)/((degree+1)*(1-rho))
    actual=float(max(abs(energy-np.log(v))))
    assert actual<remainder
    factor=rho**degree/(s*(1-rho))
    return {"degree":degree,"s":s,"minimum_transfer_eigenvalue":float(v[0]),
            "maximum_transfer_eigenvalue":float(v[-1]),"energy_error":actual,
            "energy_bound":remainder,"time16_unitary_error_bound":16*remainder,
            "magnetic_derivative_norm_error_bound":float(np.linalg.norm(ab,2)*factor),
            "stress_derivative_norm_error_bound":float(np.linalg.norm(au,2)*factor)}


def calculate():
    rows=[]
    for masses in CFG["host_masses"]:
        for reverse in (False,True):
            data=assembly(masses,reverse)
            u0=CFG["strain_values"][-1]
            if reverse and masses[0]==masses[1]:
                # Exact zero-field cancellation. A finite-field doublet need not have identifiable spin by energy.
                rows.append({"masses":masses,"reverse":reverse,"walk_certificate":walk_certificate(data,u0),"handover":transfer(data),"flat":lines(data,0.),"strained":lines(data,u0)})
                continue
            delta=CFG["strain_step"]
            slope=(lines(data,u0+delta)["mu_weighted"]-lines(data,u0-delta)["mu_weighted"])/(2*delta)
            shells=[]
            for field in CFG["field_tests"]:
                mag=-signed_gap(data,u0,field)/(2*field)
                per_field=-(signed_gap(data,u0+delta,field)-signed_gap(data,u0-delta,field))/(2*delta*field)
                shells.append({"field":field,"flux_split_moment":mag,"force_difference_over_B":per_field})
            assert abs(shells[0]["force_difference_over_B"]-2*slope)<1e-4
            rows.append({"masses":masses,"reverse":reverse,"walk_certificate":walk_certificate(data,u0),"handover":transfer(data),"flat":lines(data,0.),"strained":lines(data,u0),
                         "force_prediction_over_B":2*slope,"finite_field_comparisons":shells})
    return rows


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-7,rel_tol=2e-7)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=calculate()
    dest=HERE/"results.json"
    if check:
        assert compare(result,json.loads(dest.read_bytes()))
        print("3520 complete charged dimer, zero-field mixed spectrum and held magnetic traction verified")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
