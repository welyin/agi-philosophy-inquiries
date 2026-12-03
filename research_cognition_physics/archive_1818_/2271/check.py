"""Joint paid births, finite resonant contact and three-port readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent


def payment(levels, parent, child):
    # Number-conserving permutation of every state, including exhausted/full stores.
    matrix = np.eye(8*levels*2)
    for w in range(8):
        if w & ((1 << parent) | (1 << child)):
            continue
        for n in range(1, levels):
            for b in range(2):
                a = 2*(w*levels+n)+b
                y = 2*((w | (1 << child))*levels+n-1)+b
                matrix[[a,y]] = matrix[[y,a]]
    return matrix


def contact(levels, x, reverse_phase):
    block = np.eye(levels*2, dtype=complex)
    for n in range(1,levels):
        inds = [2*n,2*(n-1)+1]
        angle = x*math.sqrt(n/2)
        c, s = math.cos(angle), -1j*math.sin(angle)
        phase = -1 if reverse_phase and n == 3 else 1
        block[np.ix_(inds,inds)] = phase*np.array([[c,s],[s,c]])
    return block


def prepare_contact(levels, first, second, port_u, x, rival):
    operation = second @ np.kron(np.eye(8),contact(levels,x,rival)) @ first
    operation = np.kron(port_u,np.eye(levels*2)) @ operation
    energy = np.array([w.bit_count()+n+b for w in range(8)
                       for n in range(levels) for b in range(2)])
    assert np.max(abs((energy[:,None]-energy[None,:])*operation)) < 1e-12
    assert np.allclose(operation.conj().T@operation,np.eye(len(energy)),atol=1e-13)
    return operation


def tomography(operation, levels, n, p):
    # Amplitudes in each physical endpoint at a fixed initial and final receiver.
    # Columns late/early are orthogonal because they have different port number.
    fine = []
    for b in range(2):
        for f in range(2):
            change = f-b
            nf = n-1-change
            weight = [1-p,p][b]
            amps = []
            for root, start_word in enumerate((1,0)):
                col = operation[:, 2*(start_word*levels+n)+b].reshape((8,levels,2))
                words = [7 ^ (1<<i) if root == 0 else 1<<i for i in range(3)]
                vec = col[words,nf,f]
                assert np.isclose(np.sum(abs(col[:,:,f])**2), np.sum(abs(vec)**2))
                amps.append(vec)
            probabilities = weight*abs(np.array(amps))**2
            overlap = weight*amps[0]*np.conj(amps[1])
            fine.append((change,probabilities,overlap))
    out = []
    per_endpoint = np.zeros((2,3))
    kept = 0
    for d in (-1,0,1):
        selected = [row for row in fine if row[0]==d]
        prob = sum(row[1] for row in selected)
        per_endpoint += prob
        overlap = sum(row[2] for row in selected)
        kept += np.sum(abs(overlap))
        out.append({"Q_over_epsilon": d, "stock_final": n-1-d,
                    "pr_given_root_plus_minus":prob.sum(axis=1).tolist(),
                    "pr_endpoint_and_heat_for_Bell":prob.mean(axis=0).tolist()})
    assert np.allclose(per_endpoint.sum(axis=1),1)
    fine_norm = sum(np.sum(abs(row[2])) for row in fine)
    return {"Q_rows":out,"endpoint_probs_plus_minus":per_endpoint.tolist(),
            "mean_heat_over_epsilon_for_Bell":sum(r["Q_over_epsilon"]*sum(r["pr_endpoint_and_heat_for_Bell"]) for r in out),
            "F_e_Q_and_site":(1+kept)/2, "F_e_initial_final_and_site":(1+fine_norm)/2}


def solve():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    old_path=(HERE/cfg["parent"]).resolve()
    old=json.loads(old_path.read_bytes())
    old_code=runpy.run_path(str(old_path.with_name("check.py")))
    h=old_code["assemble"](old)
    t=cfg["endpoint_time_from_parent"]
    e,basis=np.linalg.eigh(h)
    u=(basis*np.exp(-1j*e*t))@basis.conj().T
    old_result=old_code["seed_readout"](h,t)["right"]
    assert old_result["input_word_for_plus_minus"] == [5,2]
    n=cfg["stock"]["initial_number"]
    levels=cfg["stock"]["levels"]
    first,second=payment(levels,0,1),payment(levels,1,2)
    # After a site-dependent physical permutation places the minority at 1,
    # the two inverse paid births deposit one quantum in the same empty store.
    inverse_births=first.T@second.T
    for encoded,decoded in zip((5,2),(1,0)):
        src=2*(encoded*levels)
        dst=2*(decoded*levels+1)
        assert inverse_births[dst,src]==1
    report={}
    for tag in ("short","long"):
        x=cfg[tag]["x_over_pi"]*math.pi
        a,b=math.cos(x/math.sqrt(2)),math.cos(x*math.sqrt(1.5))
        p=cfg[tag]["excited_probability"] if tag=="short" else -a/(b-a)
        assert 0<p<0.5
        op=prepare_contact(levels,first,second,u,x,False)
        exact=tomography(op,levels,n,p)
        ports=np.array(exact["endpoint_probs_plus_minus"])
        assert np.allclose(ports,[old_result["vacancy_endpoints"],old_result["particle_endpoints"]])
        affinity=float(np.sqrt(ports[0]*ports[1]).sum())
        rows=exact["Q_rows"]
        assert np.allclose(rows[0]["pr_given_root_plus_minus"],[p*(1-b*b),0])
        assert np.allclose(rows[2]["pr_given_root_plus_minus"],[0,(1-p)*(1-a*a)])
        assert np.isclose(exact["F_e_Q_and_site"],(1+affinity*abs((1-p)*a+p*b))/2)
        assert np.isclose(exact["F_e_initial_final_and_site"],(1+affinity*((1-p)*abs(a)+p*abs(b)))/2)
        pf=p+exact["mean_heat_over_epsilon_for_Bell"]
        exact.update({"p":p,"beta_epsilon":math.log((1-p)/p),"endpoint_affinity":affinity,
                      "terminal_Gibbs_receiver_excited_population":pf,
                      "terminal_qubit_diagonal_ergotropy_over_epsilon":max(0,2*pf-1),
                      "cosines_shell_1_2_3":[a,math.cos(x),b]})
        if tag=="long":
            rival=tomography(prepare_contact(levels,first,second,u,x,True),levels,n,p)
            assert all(np.allclose(i["pr_endpoint_and_heat_for_Bell"],j["pr_endpoint_and_heat_for_Bell"])
                       for i,j in zip(exact["Q_rows"],rival["Q_rows"]))
            exact["rival_F_e_Q_and_site"]=rival["F_e_Q_and_site"]
            dx=cfg["error_box"]["absolute_x_rad"]
            dp=cfg["error_box"]["absolute_initial_excited_probability"]
            exact["coarse_F_upper_in_error_box"]=(1+affinity*((1+math.sqrt(1.5))*dx+abs(b-a)*dp))/2
            lower=(1-p)*abs(a)+p*abs(b)-math.sqrt(1.5)*dx-abs(abs(a)-abs(b))*dp
            exact["fine_F_lower_in_error_box"]=(1+affinity*math.cos(dx)*lower)/2
            for offset in (-dx,0,dx):
                angle=x+offset
                angles=angle*np.sqrt(np.array([0.5,1.0,1.5]))
                cs=np.cos(angles)
                sn=np.sin(angles)
                for rate in (p-dp,p,p+dp):
                    jump=abs(sn[1])*((1-rate)*abs(sn[0])+rate*abs(sn[2]))
                    coarse=abs(cs[1]*((1-rate)*cs[0]+rate*cs[2]))+jump
                    fine=abs(cs[1])*((1-rate)*abs(cs[0])+rate*abs(cs[2]))+jump
                    assert (1+affinity*coarse)/2 <= exact["coarse_F_upper_in_error_box"]
                    assert (1+affinity*fine)/2 >= exact["fine_F_lower_in_error_box"]
        report[tag]=exact
    return report


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(w) for k,w in v.items()}
    if isinstance(v,list):
        return [rounded(w) for w in v]
    if isinstance(v,(float,np.floating)):
        r=round(float(v),10)
        return r if r else 0.0
    return v


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=rounded(solve())
    content=json.dumps(result,indent=2,sort_keys=True)+"\n"
    output=HERE/"results.json"
    if parser.parse_args().check:
        if output.read_text(encoding="utf-8")!=content:
            raise SystemExit("2271 results differ")
    else:
        output.write_text(content,encoding="utf-8",newline="\n")
    print("2271 main PASS "+hashlib.sha256(content.encode()).hexdigest()[:12])
