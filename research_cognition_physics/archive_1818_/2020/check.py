"""Finite first arrivals of one old excitation and their complete two-tree work instrument."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(a,b):
    np.testing.assert_allclose(a,b,atol=3e-11,rtol=0)


def tidy(v):
    return round(float(np.real(v)),12)+0.0


def distance(a):
    return np.abs(np.linalg.eigvalsh((a+a.conj().T)/2)).sum()/2


def first_arrivals(u, count):
    state=np.array([1,0,0,0],complex)
    arrivals=[]
    for _ in range(count):
        state=u@state
        arrivals.append(state[-1])
        state[-1]=0
    close(np.linalg.norm(state)**2+np.vdot(arrivals,arrivals).real,1)
    return np.array(arrivals)


def port_error(p):
    r=np.sqrt(p)
    b=1/(2-r)
    # Orthogonal companion states: |C occupied> and |C empty>.
    # Trace out the upstream residue, keep the receiver mode and the bypass reference.
    psi=np.array([0,np.sqrt(1-b),np.sqrt(b*p),0],complex)
    actual=np.outer(psi,psi.conj())+np.diag([b*(1-p),0,0,0])
    blank=np.diag([b,1-b,0,0])
    out=r/(2-r)
    close(distance(actual-blank),out)
    for b_test in np.linspace(0,1,129):
        d=b_test*p
        c2=p*b_test*(1-b_test)
        assert (d+np.sqrt(d*d+4*c2))/2<=out+1e-12
    return {"return_probability":tidy(p),"maximizing_remote_fraction":tidy(b),
            "complete_port_half_diamond":tidy(out)}


def compute():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    wire=runpy.run_path(str(HERE/cfg["wire"]))
    physics=json.loads((HERE/cfg["wire_physical_calibration"]).read_bytes())
    old=runpy.run_path(str(HERE/cfg["old_source"]))
    pair=old["block"](old["prepared_leaf_pairs"](1)[0],1)
    h=np.linalg.norm(pair)**4
    close(h,9/64)
    omega=(np.kron(pair,pair)/np.sqrt(h)).reshape(-1)
    sectors=runpy.run_path(str(HERE/cfg["two_sectors"]))["PROJ"]
    registered=json.loads((HERE/cfg["complete_instrument"]).read_bytes())
    assert set(registered["verified_source_and_tags"])=={"plus","minus"}
    h_all,_=wire["wire"]()
    idx=[8,4,2,1]
    h_one=h_all[np.ix_(idx,idx)]
    def segment(turn):
        u=wire["evolution"](h_one,turn*np.pi)
        close(u[-1,0],1j*np.sin(turn*np.pi/2)**3)
        return u
    close(segment(1)[:,0],[0,0,0,1j])
    half=segment(cfg["probe_pulse_gT_over_pi"])
    first=first_arrivals(half,2)
    close(first,[1j/np.sqrt(8),7j/8])
    p=abs(first[0])**2
    b=cfg["remote_fraction"]
    ell=b*p
    psi=np.eye(9)[:,1]     # actual ordered |0,1>, balanced between exchange sectors
    unit=np.outer(psi,psi)
    bell=np.outer(omega,omega.conj())
    def branches(ph,erase=False):
        rows=[]
        probes=[]
        for i,ps in enumerate(sectors):
            other=sectors[1-i]
            kk=[np.sqrt(b*(1-p))*ps]
            if erase:
                kk.extend([np.sqrt(1-b)*ps,ph*np.sqrt(ell)*other])
            else:
                kk.append(np.sqrt(1-b)*ps+ph*np.sqrt(ell)*other)
            lifted=[np.kron(k,np.eye(9)) for k in kk]
            cj=sum(k@bell@k.conj().T for k in lifted)
            raw=h*h*np.vdot(omega,cj@omega).real
            prob=np.trace(cj).real
            r=np.trace(ps)/9
            z=0 if erase else ph*np.sqrt((1-b)*ell)
            close(prob,(1-ell)*r+ell*(1-r))
            close(raw,h*h*((1-ell)*r*r+ell*(1-r)**2+2*np.real(z)*r*(1-r)))
            probes.append(sum(k@unit@k.conj().T for k in kk))
            rows.append({"conditional_tag":tidy(prob),"work_and_two_original_words_per_new_two_roots":tidy(raw)})
        diff=sum(distance(probes[i]-q@unit@q) for i,q in enumerate(sectors))
        close(diff,np.sqrt(ell**2+abs(z)**2))
        return rows,probes,diff
    rows={}
    probes={}
    for name,sign,erase in (("phase_plus",1,False),("phase_minus",-1,False),("copied_route",1,True)):
        sections,probes[name],d=branches(sign,erase)
        rows[name]={"plus_minus":sections,"instrument_half_diamond_to_ideal":tidy(d)}
    sign_d=sum(distance(a-c) for a,c in zip(probes["phase_plus"],probes["phase_minus"]))
    close(sign_d,2*np.sqrt((1-b)*ell))
    gap=physics["delivered_line"]
    short=first_arrivals(segment(cfg["short_pulse_gT_over_pi"]),1)
    loss=cfg["registered_core_loss_example"]
    eps_core=2*np.sqrt(9*loss/cfg["example_min_eigenweight_core"])
    eps_full=2*np.sqrt(9*loss/cfg["example_min_eigenweight_full"])
    costs={}
    for name,q in (("short_gT_pi_over_6",abs(short[0])**2),("half_gT_pi_over_2",p)):
        info=port_error(q)
        costs[name]={**info,"truncated_error_upper":tidy(info["complete_port_half_diamond"]+eps_core),
                    "full_calibration_upper":tidy(eps_full)}
    return {"round":2020,"gap":gap,"paid_source_and_new_double_tree_factors":[tidy(h),tidy(h)],
            "first_occupation_probability_per_emitted_arm":tidy(p),
            "local_energy_received_in_gaps":tidy(ell),"local_energy_same_units_as_source":tidy(gap*ell),
            "occupied_return_cross_term_absolute":tidy(np.sqrt((1-b)*ell)),
            "models":rows,"phase_models_instrument_distance":tidy(sign_d),
            "one_flag_raw_rejoin_contrast":tidy(rows["phase_plus"]["plus_minus"][0]["work_and_two_original_words_per_new_two_roots"]-
                                                rows["phase_minus"]["plus_minus"][0]["work_and_two_original_words_per_new_two_roots"]),
            "two_taps_first_arrival_weights":list(map(tidy,np.abs(first)**2)),
            "two_taps_one_old_history":port_error(np.vdot(first,first).real),
            "conditional_calibration_tradeoff_illustration":costs}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    result=compute()
    data=json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        assert json.loads(path.read_bytes())==result,"published values changed"
    else:
        path.write_bytes(data.encode())
    print("2020 OK",hashlib.sha256(data.encode()).hexdigest()[:12])
