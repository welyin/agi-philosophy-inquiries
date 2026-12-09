"""A calorimetric and imaging test of a common passive tidal coupling, with finite pulses."""
import argparse
import json
from math import exp,factorial
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def exponential(a):
    term=result=np.eye(len(a))
    for j in range(1,70):
        term=term@a/j
        result=result+term
        if np.linalg.norm(term,1)<1e-19:
            break
    return result


def configuration(cfg):
    mass=np.array(cfg["masses"],float)
    roots=np.sqrt(mass)
    centers=np.array(cfg["mean_positions"])
    np.testing.assert_allclose(mass@centers,0,atol=1e-15)
    lap=np.zeros((3,3))
    spring_ops=[]
    for i,j,k in cfg["springs"]:
        edge=np.eye(3)[i]/roots[i]-np.eye(3)[j]/roots[j]
        form=k*np.outer(edge,edge)
        lap+=form
        spring_ops.append(form/2)
    vals,v=np.linalg.eigh(lap)
    freq=np.sqrt(vals[1:])
    factor=1/np.tanh(cfg["internal_beta"]*freq/2)
    c_q,c_p=cfg["com_variances_mass_normalized"]
    cov=np.zeros((7,7))
    cov[:3,:3]=(v*np.r_[c_q,factor/(2*freq)])@v.T
    cov[3:6,3:6]=(v*np.r_[c_p,factor*freq/2])@v.T
    cov[6,6]=1
    energy=np.zeros_like(cov)
    energy[:3,:3]=lap/2
    energy[3:6,3:6]=np.eye(3)/2
    gen=np.zeros_like(cov)
    gen[:3,3:6]=np.eye(3)
    gen[3:6,:3]=-lap
    return mass,centers,cov,energy,gen,spring_ops,v


def geometry(mass,centers,axis,curvature):
    pos=np.zeros((3,7))
    pos[:,:3]=np.eye(3)
    pos[:,6]=np.sqrt(mass)*centers[:,axis]
    return pos,curvature/2*pos.T@pos


def propagation(gen,pos,eta,depth):
    extra=np.zeros((7,7))
    extra[3:6,:]=np.array(eta)[:,None]*depth*pos
    return extra


def expect(op,cov):
    return float(np.sum(op*cov.T))


def result_case(cfg,model,eta,weight):
    mass,centers,cov,energy,gen,spring_ops,v=model
    a,tau,delay=(cfg[k] for k in ("pulse_area","pulse_duration","imaging_delay"))
    drift=[exponential(gen*t) for t in (0.,delay,2*delay)]
    wait=exponential(gen*cfg["exchange_read_time"])
    w=flow=switch=internal_energy=com_energy=0.
    kinetic=np.zeros(3)
    springs=np.zeros(3)
    received=np.zeros(2)
    lap=-gen[3:6,:3]
    swap=np.block([[np.zeros((2,2)),np.eye(2)],[-np.eye(2),np.zeros((2,2))]])
    for axis,k in enumerate(cfg["tidal_hessian"]):
        pos,qm=geometry(mass,centers,axis,k)
        qg=k/2*pos.T@np.diag(eta)@pos
        kick=propagation(gen,pos,eta,k)
        for sign in (-1,1):
            u=exponential(tau*gen+sign*a*kick)
            now=u@cov@u.T
            changes=now-cov
            w+=expect(energy,changes)/2
            switch+=sign*a/tau*expect(qg,changes)/2
            slopes=[expect(qm,d@now@d.T) for d in drift]
            flow+=sign*(-3*slopes[0]+4*slopes[1]-slopes[2])/(4*delay)
            # Remove the no-drive companion's freely spreading center of mass.
            no_pulse=exponential(tau*gen)
            extra=wait@(now-no_pulse@cov@no_pulse.T)@wait.T/2
            kinetic+=np.diag(extra[3:6,3:6])/2
            springs += [expect(s,extra[:3,:3]) for s in spring_ops]
            norm_p=v.T@extra[3:6,3:6]@v
            com_energy+=norm_p[0,0]/2
            internal_energy+=expect(energy,extra)-norm_p[0,0]/2
            for index in (1,2):
                vec=v[:,index]
                block=np.zeros((2,7))
                block[0,:3]=block[1,3:6]=vec
                before=np.zeros((4,4))
                before[:2,:2]=block@extra@block.T
                after=swap@before@swap.T
                bare=np.diag([vec@lap@vec,1])/2
                received[index-1]+=expect(bare,after[2:,2:])
    np.testing.assert_allclose([switch,com_energy+internal_energy,kinetic.sum()+springs.sum()],w,atol=4e-12)
    np.testing.assert_allclose(received.sum(),internal_energy,atol=3e-14)
    total=sum(weight)
    return {"ratios":eta.tolist(),"ideal_mass_flow":float(a*(weight@eta)),
            "ideal_even_work":float(a*a/2*(weight@(eta*eta))),
            "ideal_unexplained_twice_work":float(a*a*(weight@(eta*eta)-(weight@eta)**2/total)),
            "finite_even_work":w,"finite_odd_mass_flow":flow,
            "unexplained_twice_work":2*w-flow**2/total,
            "minimum_with_readout_errors":2*(w-cfg["even_work_error"])-
            (abs(flow)+4*cfg["one_quadrupole_image_error"]/delay)**2/(total-cfg["initial_weight_sum_error"]),
            "source_switch_work":switch,"com_energy_into_reference":com_energy,"heat_into_mode_partners":internal_energy,
            "swapped_excess_into_each_internal_mode_family":received.tolist(),
            "delayed_kinetic_changes_by_body":kinetic.tolist(),"delayed_spring_energy_changes":springs.tolist()}


def null_bound(cfg,model,total):
    mass,centers,cov,energy,gen,_,_=model
    a,tau,delay=(cfg[k] for k in ("pulse_area","pulse_duration","imaging_delay"))
    order,bound=cfg["polynomial_terms"],cfg["null_abs_ratio_max"]
    # Each Taylor coefficient keeps its power in the unknown common charge ratio.
    ww=np.zeros(2*order+1)
    vv=np.zeros_like(ww)
    err=np.zeros(2)
    for axis,k in enumerate(cfg["tidal_hessian"]):
        pos,qm=geometry(mass,centers,axis,k)
        left,right=tau*gen,a*propagation(gen,pos,np.ones(3),k)
        term=np.eye(7)[None,:,:]
        poly=np.zeros((order+1,7,7))
        poly[0]=np.eye(7)
        for n in range(1,order+1):
            new=np.zeros((n+1,7,7))
            new[:-1]+=left@term/n
            new[1:]+=right@term/n
            poly[:n+1]+=new
            term=new
        matrix=[exponential(gen*d) for d in (delay,2*delay)]
        slope=(-3*qm+4*matrix[0].T@qm@matrix[0]-matrix[1].T@qm@matrix[1])/(2*delay)
        z=np.linalg.norm(left,2)+bound*np.linalg.norm(right,2)
        remainder=exp(z)*z**(order+1)/factorial(order+1)
        ratio=np.trace(cov)*remainder*(2*exp(z)+remainder)
        err+=ratio*np.array([np.linalg.norm(energy,2),np.linalg.norm(slope,2)])
        for j,aj in enumerate(poly):
            for l,al in enumerate(poly):
                transformed=aj@cov@al.T
                if (j+l)%2==0:
                    ww[j+l]+=expect(energy,transformed)
                else:
                    vv[j+l]+=expect(slope,transformed)
        ww[0]-=expect(energy,cov)
    polynomial=-np.convolve(vv,vv)/total
    polynomial[:len(ww)]+=2*ww
    flow_bound=np.sum(abs(vv)*bound**np.arange(len(vv)))
    eval_bound=np.sum(abs(polynomial)*bound**np.arange(len(polynomial)))
    remainder=2*err[0]+(2*flow_bound+err[1])*err[1]/total
    return {"ratio_interval":[-bound,bound],"finite_null_abs_residual_upper":float(eval_bound+remainder+1e-9),
            "polynomial_coefficient_bound":float(eval_bound),"analytic_tail_bound":float(remainder),
            "floating_point_allowance":1e-9}


def calculate():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    model=configuration(cfg)
    mass,centers,cov,_,_,_,_=model
    weight=np.zeros(3)
    for ax,k in enumerate(cfg["tidal_hessian"]):
        pos,_=geometry(mass,centers,ax,k)
        weight+=k*k*np.diag(pos@cov@pos.T)
    alt=np.ones(3)
    shift=cfg["alternative_first_ratio_increase"]
    alt[0]+=shift
    alt[1]-=shift*weight[0]/weight[1]
    common=result_case(cfg,model,np.ones(3),weight)
    unequal=result_case(cfg,model,alt,weight)
    bounds=null_bound(cfg,model,sum(weight))
    assert unequal["minimum_with_readout_errors"]>bounds["finite_null_abs_residual_upper"]
    assert abs(common["unexplained_twice_work"])<bounds["finite_null_abs_residual_upper"]
    return {"initial_mass_weights":weight.tolist(),"initial_weight_sum":float(sum(weight)),
            "common":common,"unequal":unequal,"finite_null":bounds}


def compare(obj,saved):
    if isinstance(obj,dict):
        assert obj.keys()==saved.keys()
        for k in obj:
            compare(obj[k],saved[k])
    else:
        np.testing.assert_allclose(obj,saved,atol=5e-10,rtol=3e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    results=calculate()
    target=HERE/"results.json"
    if checking:
        compare(results,json.loads(target.read_bytes()))
        print("3294 nonuniform tide: even work, imaged current, null family and partner energy ledger verified")
    else:
        target.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8")
