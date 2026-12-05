"""Dense instruments on ticket, compensated cargo doublet, old partner, signal and 3-rung reference."""
import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
I = np.eye(2)
Z = np.diag([1.,-1.])
Y = np.array([[0,-1j],[1j,0]])
H = np.array([[1.,1.],[1.,-1.]])/math.sqrt(2)
P = [np.diag(x) for x in ([1.,0.],[0.,1.])]


def tens(*xs):
    out = np.asarray(xs[0])
    for x in xs[1:]:
        out = np.kron(out,x)
    return out


def projector(x):
    return np.outer(x,x.conjugate())


def evolve(u,rho):
    return u@rho@u.conjugate().T


def spectral_gate(op, factor):
    vals,vec = np.linalg.eigh(op)
    return (vec*np.exp(-1j*factor*vals))@vec.conjugate().T


def reference_state(amplitude, separate):
    slots=3
    v=np.sin(np.pi*np.arange(1,slots+1)/(slots+1))*math.sqrt(2/(slots+1))
    d=np.array([1.,amplitude])/math.sqrt(1+amplitude*amplitude)
    rho=projector(tens(d,v))
    ns,nr=np.repeat([0,1],slots),np.tile(np.arange(slots),2)
    sector=(ns[:,None]+nr[:,None])==(ns[None,:]+nr[None,:])
    if separate:
        sector=(ns[:,None]==ns[None,:]) & (nr[:,None]==nr[None,:])
    return np.where(sector,rho,0)


def read_one(p_plus,q,amplitude,angle,separate=False):
    # Labels + and - on an already projected cargo. The old ticket is left in place.
    witnesses=[np.array([1.,0.]), np.array([1.,1j])/math.sqrt(2)]
    joint=np.zeros((8,8),complex)
    for bit,w in enumerate((p_plus,1-p_plus)):
        joint+=w*tens(P[bit],P[bit],projector(witnesses[bit]))
    # Physical energy doublet |g,k>,|e,k-gap> has this exact logical matrix.
    # Any conditional stock used to admit it is keyed by the pre-existing classical ticket.
    zphase=spectral_gate(Z,(q+1)*angle/2)
    rephase=tens(I,H@zphase@H,I)
    joint=evolve(rephase,joint)
    # Dephase the measured intermediate cargo in its energy/work doublet.
    joint=sum(tens(I,cut,I)@joint@tens(I,cut,I) for cut in P)
    rho=tens(joint,reference_state(amplitude,separate))
    raise_s=np.array([[0.,0.],[1.,0.]])
    lower_r=np.diag(np.ones(2),1)
    transfer=tens(raise_s,lower_r)
    op=transfer+transfer.T
    charge=np.diag([0,1,2,1,2,3])
    np.testing.assert_allclose(op@charge,charge@op)
    rho=evolve(tens(I,H,I,np.eye(6)),rho)
    gate=tens(I,P[0],I,spectral_gate(op,angle/2))+tens(I,P[1],I,spectral_gate(op,-angle/2))
    rho=evolve(gate,rho)
    view=[]
    for r in range(2):
        yprob=[]
        for s in (1,-1):
            effect=tens(P[r],(I+s*Y)/2,I,np.eye(6))
            yprob.append(float(np.trace(effect@rho).real))
        view.append(yprob)
    events=np.array(view)
    np.testing.assert_allclose(events.sum(axis=1),[p_plus,1-p_plus],atol=2e-14)
    # Directly retain the nonorthogonal old partner, never observing it.
    cube=rho.reshape(2,2,2,6,2,2,2,6)
    end=np.einsum("abcjabdj->cd",cube)
    old=p_plus*projector(witnesses[0])+(1-p_plus)*projector(witnesses[1])
    defect=float(np.max(abs(end-old)))
    assert defect<2e-14
    return events,defect


def run():
    cfg09=json.loads((ROOT/"../2809/inputs.json").read_text(encoding="utf8"))
    cfg03=json.loads((ROOT/"../2803/results.json").read_text(encoding="utf8"))
    e=cfg09["drive_epsilon"]
    theta=math.pi/3
    v=2*e*math.sqrt(.5)*math.sin(theta)/(1+e*e)
    rows=[]
    witness=0.
    for q,sign in ((-1,1),(2,-1)):
        probs=[]
        for pop in (.23,.67):
            events,defect=read_one(pop,q,e,theta)
            witness=max(witness,defect)
            corr=float(np.sum(events*np.array([[1,-1],[-1,1]])))
            py=float(events[:,0].sum())
            shuffled=(2*pop-1)*(2*py-1)
            np.testing.assert_allclose(corr,sign*v,atol=1e-14)
            np.testing.assert_allclose(py,(1+sign*v*(2*pop-1))/2,atol=1e-14)
            assert abs(shuffled)<abs(corr)
            bad,_=read_one(pop,q,e,theta,True)
            np.testing.assert_allclose(bad[:,0],bad[:,1],atol=1e-14)
            probs.append(py)
            rows.append({"q":q, "ticket_probability":pop,"joint_ticket_output":events.tolist(),
                         "correlation":corr,"shuffled_correlation":shuffled})
        np.testing.assert_allclose(probs[1]-probs[0],sign*v*(.67-.23),atol=1e-14)
    assert (-1)%3==2%3
    setup=json.loads((ROOT/"inputs.json").read_text(encoding="utf8"))
    a,b=setup["source_error"],setup["reference_error"]
    worst_slope=1.
    worst_conditional=1.
    for sign,ap,am,bp,bm in product((1,-1),(0,a),(0,a),(-b,b),(-b,b)):
        # Columns are initial +/-, rows are intermediate +/-; the recorded bit is classical.
        first=np.array([[1-ap,am],[ap,1-am]])
        if sign<0:
            first=first[::-1]
        terminal=np.array([(1+v)/2+bp,(1-v)/2+bm])@first
        worst_slope=min(worst_slope,float(sign*(terminal[0]-terminal[1])))
        worst_conditional=min(worst_conditional,float(sign*(2*terminal[0]-1)),
                              float(-sign*(2*terminal[1]-1)))
    np.testing.assert_allclose(worst_slope,(1-2*a)*(v-2*b),atol=2e-14)
    np.testing.assert_allclose(worst_conditional,(1-2*a)*v-2*b,atol=2e-14)
    field_bounds=[worst_slope*x-2*setup["possible_context_drift_per_probability"]
                  for x in cfg03["conditional_sign_contrast_lower_by_population"]]
    assert min(field_bounds)>2e-6
    return {"visibility":v,"reference_and_field_holdout":rows,"old_partner_max_residual":witness,
            "worst_signed_conditional_moment":worst_conditional,
            "worst_signed_slope":worst_slope,"terminal_field_bounds_with_registered_errors":field_bounds,
            "ideal_terminal_field_contrast_lower_per_old_history":
              [v*x for x in cfg03["conditional_sign_contrast_lower_by_population"]]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    result=run()
    path=ROOT/"independent_results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        old=json.loads(path.read_text(encoding="utf8"))
        for x,y in zip(result["reference_and_field_holdout"],old["reference_and_field_holdout"],strict=True):
            for key in x:
                np.testing.assert_allclose(x[key],y[key],atol=2e-13,rtol=1e-12)
    print(result["visibility"],result["old_partner_max_residual"])
