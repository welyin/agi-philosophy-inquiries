"""Reconstruct eight-tone trajectories and audit ordering and acquisition time."""
import argparse
import hashlib
import itertools
import json
import math
import runpy
import sqlite3
import struct
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = [273, 275, 276, 281]
EIGHT = range(8)

def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))

def extract(db_path, notebook_frame):
    # The 2026 authors' public archive embeds an SQLite database and a notebook.
    # Accept either the .ipynb member or its raw local ZIP frame for replay.
    raw = notebook_frame.read_bytes()
    if raw.startswith(b"PK\x03\x04"):
        n,m = struct.unpack_from("<HH",raw,26)
        raw = zlib.decompress(raw[30+n+m:],-15)
    nb = json.loads(raw)
    def durations(cell):
        import re
        lines = "".join("".join(v.get("text",[])) for v in nb["cells"][cell]["outputs"])
        return list(map(float,re.findall(r"Total Duration: (\d+(?:\.\d+)?) seconds",lines)))
    with sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        run_range = list(db.execute("select min(run_id),max(run_id) from runs").fetchone())
        by_run = {}
        blueprints = []
        for run in RUNS:
            table,blueprint,t1,t0,done = db.execute(
                "select result_table_name, BlueprintMetadata, completed_timestamp, run_timestamp, is_completed "
                "from runs where run_id=?", (run,)).fetchone()
            assert done
            blueprints.append(blueprint)
            tensor = np.full((8,10,100,8),-1, dtype=np.int8)
            tones = [x[0] for x in db.execute(f"select distinct vInstr_aESR_freq from [{table}] "
                "where vInstr_aESR_freq is not null order by vInstr_aESR_freq")]
            assert len(tones)==8
            query = f"select vInstr_Target_state,vInstr_Repetition,vInstr_Shot,vInstr_aESR_freq,vInstr_E_SPIN_UP_CTN from [{table}] where vInstr_E_SPIN_UP_CTN is not null"
            for target,rep,cycle,tone,bit in db.execute(query):
                idx = (target,rep-1,cycle-1,tones.index(tone))
                assert tensor[idx] == -1 and bit in (0,1)
                tensor[idx] = bit
            assert tensor.min()>=0
            on=sum(int(tensor[i,:,:,i].sum()) for i in EIGHT)
            # The second numeric channel is used here only to check which
            # frequency slots have any hardware activity, not to model the
            # number or energy of electron tunnels.
            other_channel = {}
            for target,tone,count in db.execute(f"select vInstr_Target_state0,vInstr_aESR_freq0, "
                    f"sum(case when vInstr_TUNNEL_CTN<>0 then 1 else 0 end) from [{table}] "
                    "where vInstr_TUNNEL_CTN is not null group by 1,2"):
                other_channel[target,tone]=count
            off_other = sum(other_channel[i,tones[j]] for i in EIGHT for j in EIGHT if j!=i)
            rows = []
            for target in EIGHT:
                for rep, bits in enumerate(tensor[target],1):
                    labels=np.where(bits.sum(axis=1)==1,np.argmax(bits,axis=1),8)
                    hist = np.bincount(labels, minlength=9)
                    adjacent = np.sum((labels[::2]<8) & (labels[::2]==labels[1::2]))
                    rows.append([target,rep,hist[:8].tolist(),int(adjacent),
                                 bits[:5].sum(axis=0).tolist(),bits[-5:].sum(axis=0).tolist()])
            by_run[str(run)]={"acquisition_s":t1-t0,"ESR_offset_Hz":tones,
                "on_target_bright":on,"off_target_bright":int(tensor.sum())-on,
                "off_target_nonzero_other_channel_of_56000":off_other,"series":rows}
        assert all(b == blueprints[0] for b in blueprints)
    src = {"release":"https://doi.org/10.5281/zenodo.18522131","article":"https://doi.org/10.1103/jtn1-wzyl",
        "zip_md5":"f5b088caf9e2f7414f6344664abfb956",
        "members":["data/Queenie_BCLM_202505.db","figures/fig3/fig3.ipynb"],
        "blueprint_sha256":hashlib.sha256(blueprints[0].encode("utf-8")).hexdigest(),
        "notebook_sha256":hashlib.sha256(raw).hexdigest(), "may_run_id_range":run_range,
        "april_notebook_RR_durations_s":durations(9),"april_notebook_AR_durations_s":durations(20),
        "april_RR_passes":[2,3,4,5,6,8],"april_AR_passes":[2,3,4,5,6],
        "april_notebook_RR_records":80000,"april_notebook_AR_records":160000,
        "series_fields":["prepared_target","repetition","valid_label_histogram","paired_equal_valid","first5_bit_counts","last5_bit_counts"],"runs":by_run}
    return src

def falling(n, order):
    return math.prod(n-j for j in range(order))

def permutation_moments(hist):
    n = 100
    m = n//2
    a2 = [falling(nj,2) for nj in hist]
    p = sum(a2)/falling(n,2)
    p4 = (sum(falling(nj,4) for nj in hist)+sum(a2)**2-sum(v*v for v in a2))/falling(n,4)
    return m*p, m*p*(1-p) + m*(m-1)*(p4-p*p)

def derive(data):
    rows = data["runs"]["273"]["series"]
    votes=np.zeros((8,8),dtype=int)
    for target,rep,hist,a,first,last in rows:
        votes[target]+=first
    scores = [(sum(int(votes[i,perm[i]]) for i in EIGHT),perm) for perm in itertools.permutations(EIGHT)]
    scores.sort(reverse=True)
    best, mapping = scores[0]
    assert best > scores[1][0]
    def decode(arr):
        mx=max(arr)
        return mapping.index(arr.index(mx)) if arr.count(mx)==1 else 8
    out = {}
    for key, run in data["runs"].items():
        early = np.zeros((8,9),dtype=int)
        late = np.zeros((8,9),dtype=int)
        paired = np.zeros((2,2),dtype=int)
        obs,mu,var,erased=0,0.,0.,0
        for target,rep,hist,same,first,last in run["series"]:
            pred1,pred2=decode(first),decode(last)
            early[target,pred1]+=1
            late[target,pred2]+=1
            paired[int(pred1==target),int(pred2==target)]+=1
            a,b=permutation_moments(hist)
            obs+=same;mu+=a;var+=b
            erased+=100-sum(hist)
        d=obs-mu
        i,j=int(paired[1,0]),int(paired[0,1])
        sign_p=min(1.,2*sum(math.comb(i+j,k) for k in range(min(i,j)+1))/(2**(i+j)))
        out[key]={"early_correct_of_80":int(early.diagonal().sum()),"late_correct_of_80":int(late.diagonal().sum()),
            "acquisition_s":run["acquisition_s"],
            "on_off_target_bright":[run["on_target_bright"],run["off_target_bright"]],
            "off_target_nonzero_other_channel_of_56000":run["off_target_nonzero_other_channel_of_56000"],
            "early_late_ties":[int(early[:,8].sum()),int(late[:,8].sum())],
            "paired_correct_to_wrong_wrong_to_correct":[i,j],"two_sided_exact_mcnemar":sign_p,
            "undecodable_sweeps_of_8000":erased,"equal_adjacent_pairs_of_4000":obs,
            "exchangeable_conditional_expectation":mu,"exchangeable_conditional_sd":math.sqrt(var),
            "one_sided_Cantelli_upper_assuming_independent_blocks":var/(var+d*d) if d>0 else 1.,
            "early_confusion":early.tolist(),"late_confusion":late.tolist()}
    ar=np.array(data["april_notebook_AR_durations_s"])*1000/data["april_notebook_AR_records"]
    rr=np.array(data["april_notebook_RR_durations_s"])*1000/data["april_notebook_RR_records"]
    n=np.array(data["april_AR_passes"])
    line=ar[0]+(ar[2]-ar[0])*(n-2)/2
    return {"calibration":{"target_to_tone":list(mapping),"best_training_score":best,"runner_up_score":scores[1][0]},
        "time_order_and_initial_target_memory":out,
        "notebook_wall_time":{"AR_ms_per_nominal_record":ar.tolist(),"RR_ms_per_nominal_record":rr.tolist(),
            "AR2_AR4_pred_all_ms":line.tolist(),"AR_measured_minus_prediction_ms":(ar-line).tolist(),
            "increment_ms":(ar[2]-ar[0])/2,"wall_ratio_RR3_over_AR2":float(rr[1]/ar[0])}}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source-db",type=Path)
    parser.add_argument("--fig3",type=Path)
    parser.add_argument("--write-inputs",action="store_true")
    args=parser.parse_args()
    if (args.source_db is None)!=(args.fig3 is None):
        parser.error("--source-db and --fig3 must be provided together")
    if args.write_inputs and args.source_db is None:
        parser.error("--write-inputs requires both source files")
    compare=runpy.run_path(str(HERE.parent/"3728"/"check.py"))["compare"]
    if args.source_db is not None:
        raw=extract(args.source_db,args.fig3)
        if args.write_inputs:
            (HERE/"inputs.json").write_text(json.dumps(raw,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
        else:
            compare(raw,read("inputs.json"))
    result = derive(read("inputs.json"))
    if args.check:
        compare(result,read("results.json"))
        print("PASS 3748 separate charge-window trajectories, target retention and real acquisition time")
    else:
        print(json.dumps(result,indent=2))
