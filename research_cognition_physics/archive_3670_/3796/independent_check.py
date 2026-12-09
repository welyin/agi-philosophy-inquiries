"""Third-pulse support probabilities from a thermal left well; no electronic postselection."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
spec=importlib.util.spec_from_file_location("strengths_3793",HERE/"../3793/check.py")
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
np=prev.np
def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def evolve(cfg):
    earlier=read(cfg["parent"])
    el,er,l,r,b,q,hk=prev.wells(earlier)
    dim=len(el)
    models={f"four_{i}":prev.quartet(dim,phi) for i,phi in enumerate(cfg["quartet_phases_rad"])}
    models.update({f"local_{i}":r.conj().T @ (np.exp(2j*q*i*b)[:,None]*l) for i in cfg["local_phase_slopes"]})
    j=cfg["tunnel_MHz"]*.0005
    T=cfg["pulse_ns"]
    phases=2*np.pi*np.arange(cfg["phase_steps"])/cfg["phase_steps"]
    outputs={}
    for name,w in models.items():
        h=np.block([[np.diag(el),-j*w.conj().T],[-j*w,np.diag(er)]])
        e,v=np.linalg.eigh(h)
        S=(v*np.exp(-2j*np.pi*(e-e[0])*T))@v.conj().T
        # Block indexing [output][input], with 0=L and 1=R.
        block=[[S[i*dim:(i+1)*dim,k*dim:(k+1)*dim] for k in (0,1)] for i in (0,1)]
        rows={}
        for d1,d2 in cfg["wait_pairs_ns"]:
            D1=[np.exp(-2j*np.pi*d1*z) for z in (el,er)]
            D2=[np.exp(-2j*np.pi*d2*z) for z in (el,er)]
            paths={}
            for k in (0,1):
                for m in (0,1):
                    before=D1[k][:,None]*block[k][0]
                    second=D2[m][:,None]*(block[m][k]@before)
                    for end in (0,1):
                        paths[end,k,m]=block[end][m]@second
            # k,m are the positions at the first and second waits.
            for temp in cfg["temperature_K"]:
                p=np.exp(-(el-el[0])*hk/temp)
                p/=p.sum()
                direct=paths[1,0,1]
                triple=paths[1,1,0]
                c2=np.sum(triple*direct.conj()*p)
                raw=[]
                work=[]
                dephased=sum(np.sum(abs(paths[1,k,m])**2*p) for k in (0,1) for m in (0,1))
                for phase in phases:
                    end_prob=[]
                    energy=0.
                    for end,levels in enumerate((el,er)):
                        amplitude=sum(np.exp(1j*(m-k)*phase)*paths[end,k,m] for k in (0,1) for m in (0,1))
                        pop=(abs(amplitude)**2)@p
                        end_prob.append(float(pop.sum()))
                        energy+=(levels-el[0])@pop
                    assert abs(sum(end_prob)-1)<1e-9
                    raw.append(end_prob[1])
                    work.append(float((energy-(el-el[0])@p)*1000))
                observed=np.mean(np.array(raw)*np.exp(2j*phases))
                assert abs(observed-c2)<4e-10
                bound=np.sqrt(np.sum(abs(triple)**2*p)*np.sum(abs(direct)**2*p))
                assert abs(c2)<=bound+1e-10
                rows[f"{d1},{d2},{temp}"]={"joint_spectator_path_coefficient":[float(c2.real),float(c2.imag)],
                    "first_coefficient_re_im":[float(np.mean(np.array(raw)*np.exp(1j*phases)).real),
                                                float(np.mean(np.array(raw)*np.exp(1j*phases)).imag)],
                    "phase_samples_P_right":raw,"source_work_over_h_MHz":work,
                    "dephased_both_waits_P_right":float(dephased),"path_Cauchy_upper":float(bound)}
        outputs[name]=rows
    return outputs


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    out=evolve(read("independent_inputs.json"))
    path=HERE/"independent_results.json"
    if ap.parse_args().check:
        assert prev.agrees(out,read(path))
        print("3796 five phase readings, full three-pulse source work and path decomposition reproduced")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
