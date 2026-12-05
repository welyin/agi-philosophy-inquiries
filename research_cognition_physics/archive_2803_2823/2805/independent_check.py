"""Independent calculation on all colour indices of the three occupied string sectors."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def su2(rng):
    a,b,c,d=rng.normal(size=4)
    return np.array([[a+1j*b,c+1j*d],[-c+1j*d,a-1j*b]])/math.sqrt(a*a+b*b+c*c+d*d)


def rotate_pair(v,left,right,angle):
    rows=np.arange(left,right)
    cols=np.arange(right,right+v.shape[0])
    assert len(rows)==v.shape[1]
    matrix=np.eye(84,dtype=complex)
    matrix[np.ix_(rows,rows)]+=(math.cos(angle)-1)*np.eye(len(rows))
    matrix[np.ix_(cols,cols)]+=(math.cos(angle)-1)*v@v.conj().T
    matrix[np.ix_(cols,rows)]+=1j*math.sin(angle)*v
    matrix[np.ix_(rows,cols)]+=1j*math.sin(angle)*v.conj().T
    return matrix


def colour_setup():
    sing=np.array([1,0,0,1])/math.sqrt(2)
    insert1=np.kron(np.eye(4),sing[:,None])
    insert2=np.kron(np.eye(16),sing[:,None])
    rng=np.random.default_rng(2805)
    defect=0.
    for _ in range(9):
        actions=[]
        for _ in range(3):
            a=su2(rng)
            actions.append(np.kron(a.conj(),a))
        g0=actions[0]
        g1=np.kron(g0,actions[1])
        g2=np.kron(g1,actions[2])
        defect=max(defect,float(np.max(abs(g1@insert1-insert1@g0))),
                   float(np.max(abs(g2@insert2-insert2@g1))))
    assert defect<1e-13
    before=np.r_[sing,np.zeros(80)].astype(complex)
    splitter=rotate_pair(insert1,0,4,math.pi/4)
    forward=rotate_pair(insert2,4,20,math.pi/2)
    for gate in (splitter,forward):
        np.testing.assert_allclose(gate.conj().T@gate,np.eye(84),atol=1e-13)
    return before,splitter,forward,defect


def transported_word(probability):
    # One unknown neutral word entangled with the thermal two-level reader and an old witness.
    rng=np.random.default_rng(5280)
    original=rng.normal(size=(2,2,3))+1j*rng.normal(size=(2,2,3))
    original/=np.linalg.norm(original)
    after=np.zeros((2,3,3,2,53,3),dtype=complex)
    for axis in range(2):
        amplitude=math.sqrt([1-probability,probability][axis])
        for word in range(2):
            a,b=(1+word,0) if axis==0 else (0,1+word)
            for d in range(2):
                result=d^axis
                k=26+8*(d-result)
                assert 0<=k<=52
                assert abs(3.2*result+.4*k-3.2*d-.4*26)<1e-12
                after[axis,a,b,result,k,:]=amplitude*original[word,d,:]
    old_state=original.reshape(-1,3)
    new_state=after.reshape(-1,3)
    defect=float(np.max(abs(new_state.conj().T@new_state-old_state.conj().T@old_state)))
    assert defect<1e-13
    # Zero is the empty route slot. There is never a copy at both ends.
    assert np.linalg.norm(after[:,1:,1:])==0
    return defect


def study():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    hot=json.loads((HERE/"../../archive_2787_2802/2795/results.json").read_text(encoding="utf8"))
    p=[entry["flag"] for entry in hot["cases"]]
    init,half,full,intertwiner_error=colour_setup()
    first=half@init
    rms=[]
    rows=[]
    for angle in cfg["angle_fractions_pi"]:
        phase=np.ones(84,dtype=complex)
        phase[4:]*=np.exp(-1j*np.pi*angle)
        final=full@half.conj().T@(phase*first)
        q=float(np.vdot(final[20:],final[20:]).real)
        assert abs(q-math.sin(math.pi*angle/2)**2)<2e-14
        expected=2*.8*q
        for history in p:
            gross=0.
            heat=0.
            y=0.
            for arrived in (0,1):
                for old_bit in (0,1):
                    weight=[1-q,q][arrived]*[1-history,history][old_bit]
                    end=arrived^old_bit
                    work=3.2*(end-old_bit)
                    y+=weight*end
                    heat+=weight*work
                    gross+=weight*(4*.4*arrived+work)
            assert abs(heat-3.2*(1-2*history)*q)<1e-12
            assert abs(gross-heat-expected)<1e-12
            rows.append({"phase_pi_units":angle,"thermal_input":history,"delivered":q,
                         "reader_population":y,"half_edge_and_reader_payment":gross})
        # Dephasing tracing an orthogonal path tag before recombination.
        sectors=(np.r_[first[:4],np.zeros(80)],np.r_[np.zeros(4),first[4:]])
        dephased=sum(np.linalg.norm((full@half.conj().T@(phase*s))[20:])**2 for s in sectors)
        assert abs(dephased-.5)<2e-14
        rms.append(transported_word(q))
    outputs=[x["reader_population"] for x in rows]
    contrast=(outputs[-1]-outputs[-3])-(outputs[-2]-outputs[-4])
    assert contrast-4*cfg["per_thermal_output_absolute_error"]>.010
    earliest=cfg["late_choice"]+2*cfg["edge_length"]/cfg["c0"]
    assert cfg["early_read"]<earliest
    return {"colour_direct_sum_dimension":84,"max_intertwiner_defect":intertwiner_error,
            "max_unknown_partner_defect":max(rms),"terminal_double_difference":contrast,
            "early_lightcone_threshold":earliest,"angle_and_thermal_results":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    result=study()
    path=HERE/"independent_results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    else:
        saved=json.loads(path.read_text(encoding="utf8"))
        for row,old in zip(result["angle_and_thermal_results"],saved["angle_and_thermal_results"],strict=True):
            for key,val in row.items():
                np.testing.assert_allclose(val,old[key],atol=1e-12,rtol=1e-12)
    print(*(result[k] for k in ("max_intertwiner_defect","max_unknown_partner_defect","terminal_double_difference")))
