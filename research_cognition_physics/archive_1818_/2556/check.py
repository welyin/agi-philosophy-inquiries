"""Logical spin and geometric shapes in exactly the same thermal collision."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("boundary_collision_2555",HERE.parent/"2555/check.py")
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)


def logical_coordinates(s, bits):
    z=s & 1
    relative=s ^ (((1<<bits)-1)*z)
    return z, relative>>1


def verify_blocks(side):
    states, dx, dy=previous.face_counts(side)
    bits=side*side
    mask=(1<<bits)-1
    ell=dx+dy
    assert np.array_equal(ell,ell[mask^states])
    assert np.array_equal(np.bincount(ell),2*np.bincount(ell[::2]))
    seen=0
    for site in range(bits):
        for s in range(0,len(states),2):
            for j in range(4):
                outputs=[]
                for source in [s,s^mask]:
                    dest=source^(1<<site)
                    delta=int(ell[dest]-ell[source])//2
                    receipt=previous.packet_match(2,j,delta)
                    changed=receipt is not None
                    if not changed:
                        dest,receipt=source,j
                    outputs.append((*logical_coordinates(dest,bits),receipt,changed))
                z0,r0,j0,changed=outputs[0]
                z1,r1,j1,_=outputs[1]
                assert r0==r1 and j0==j1 and z1==1-z0
                assert z0 == int(site==0 and changed)
                seen+=1
    return seen


def closed_histories(side):
    states, dx, dy=previous.face_counts(side)
    ell=dx+dy
    half=[i for i in range(side*side) if (i%side)<side//2]
    translated=lambda i:(i//side)*side+(i%side+side//2)%side
    def walk(sites):
        spin=0
        trace=[]
        anchor_flag=0
        for site in sites:
            dest=spin^(1<<site)
            charge=int(ell[dest]-ell[spin])//2
            packet=next(j for j in range(4) if previous.packet_match(2,j,charge) is not None)
            output=previous.packet_match(2,packet,charge)
            anchor_flag^=int(site==0)
            trace.append([int(ell[dest])+side**2,packet,output])
            spin=dest
        return spin,anchor_flag,trace
    returned, f0, trace0=walk(half+list(reversed(half)))
    crossed, f1, trace1=walk(half+[translated(i) for i in reversed(half)])
    assert trace0==trace1 and returned==0 and crossed==(1<<(side*side))-1
    assert (f0,f1)==(0,1)
    bell=np.eye(2).reshape(-1)/np.sqrt(2)
    flip=np.kron(np.array([[0.,1.],[1.,0.]]),np.eye(2))
    rho=np.outer(bell,bell)
    mixed=(rho+flip@rho@flip)/2
    corrected=(rho+flip@(flip@rho@flip)@flip)/2
    return {"identical_receipts_and_areas":trace0,"actual_anchor_flip_parities":[f0,f1],
            "bell_return_if_no_path_bit":round(float(bell@mixed@bell),8),
            "bell_return_if_corrected":round(float(bell@corrected@bell),8)}


def solve():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    side=cfg["enumeration_side"]
    return {"matched_complement_pairs_with_site_and_packet":verify_blocks(side),
            "accessible_relative_shapes_with_anchor":2**(side**2-1),
            "distinct_full_labels":2**(side**2),
            "same_geometry_time_series":closed_histories(cfg["hidden_loop_side"])}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    raw=(json.dumps(solve(),indent=2)+"\n").encode()
    output=HERE/"results.json"
    if parser.parse_args().check:
        assert output.read_bytes()==raw
        print("2556 main",hashlib.sha256(raw).hexdigest()[:12])
    else:
        output.write_bytes(raw)
