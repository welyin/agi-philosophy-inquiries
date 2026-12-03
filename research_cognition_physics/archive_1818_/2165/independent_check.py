"""Independent same-file rank audit of Wang et al., physical unit is MeV/c."""
import argparse
import hashlib
import io
import json
import pickle
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = "33d31f2f294605db90b155298c84909195d47fb7"
# file key, rounded charge step in e, corrected |p_x| in MeV/c, local
# control windows, control amplitudes >= corrected / >= unsubtracted amplitude.
SOURCE_ROWS = [
    ("20230925","eb59c5c73a558dc9a30445014e52f33c11461b95ca36b5eb7003cf681506ed9d",[
        [573,1,62.169379,1000,304,369],
        [594,26,180.047266,1000,2,1],
        [598,9,228.985949,1000,1,2],
        [762,2,31.414336,1000,580,794],
        [785,22,319.180967,1000,0,2],
        [912,1,67.780526,1000,136,98],
        [1264,4,110.444618,1000,41,108],
        [1273,7,203.008383,999,4,8],
        [1388,14,109.850889,999,21,8],
        [1450,4,150.615508,1000,54,75],
        [1721,1,44.625465,1000,269,325],
    ]),
    ("20231030","0ccea2593b3eff271ce3d5f461f2d73a86d4bec7f11e09d2ba46d149f258c2a1",[
        [86,28,372.34406,1000,2,2],
        [88,13,148.17273,1000,85,78],
        [96,11,72.298314,1000,237,317],
        [102,18,187.22009,1000,2,2],
        [104,1,0.62648,1000,999,998],
        [107,1,121.859157,1000,3,3],
        [118,0,79.810381,999,152,143],
        [159,44,551.148269,1000,0,1],
        [165,12,136.278834,999,0,0],
        [171,8,157.549019,1000,1,1],
        [176,3,163.452708,1000,2,2],
        [206,19,221.421477,1000,0,2],
        [218,6,13.713841,1000,743,790],
        [220,19,236.612686,1000,0,0],
        [227,13,101.0778,1000,0,0],
        [233,41,556.753248,1000,0,1],
        [235,1,18.303011,1000,687,665],
        [236,24,250.61117,1000,0,0],
        [239,9,120.380539,999,6,5],
        [249,4,205.048099,999,0,0],
        [260,1,56.091827,1000,95,97],
        [264,30,302.886792,1000,0,0],
        [271,20,173.719195,1000,0,0],
        [277,1,84.284841,1000,9,9],
        [281,21,211.372657,1000,0,0],
        [294,36,402.040902,1000,1,1],
        [316,8,53.149088,1000,261,438],
        [348,37,489.051403,1000,3,5],
        [355,23,265.270141,1000,7,5],
        [359,18,246.088861,1000,41,44],
        [361,15,160.603207,1000,218,298],
        [414,57,190.749713,1000,551,336],
        [423,1,29.779133,1000,599,635],
        [428,30,497.302892,1000,0,0],
        [432,2,18.634192,999,598,499],
        [436,1,13.196183,1000,677,656],
        [440,0,30.562963,1000,301,302],
        [452,14,32.201723,1000,344,36],
    ]),
    ("20231030_2","7fd0b4c7ca92af06b8702d73d7550e03075e0fe9107f08ba475f8fcbbde3a9b4",[
        [5,4,136.1202,1000,61,82],
        [49,13,15.307197,1000,826,562],
        [106,12,2.632276,1000,949,499],
        [155,1,8.719799,1000,813,775],
        [349,2,41.388057,999,261,256],
        [465,29,309.593686,1000,9,13],
        [477,20,48.276922,1000,176,899],
        [609,14,202.701592,1000,2,2],
        [675,13,144.335382,1000,8,11],
        [676,51,544.428383,1000,1,1],
        [970,52,414.451803,1000,0,0],
        [1369,11,229.955821,1000,1,1],
    ]),
    ("20231121","5c62d2421cd1ac56b7d2d010dabd3ed4cbdc5d0d8bd0fc0b6936b63a1b87efd6",[
        [268,29,217.860457,1000,1,1],
        [271,1,72.334504,1000,25,25],
        [276,43,433.224149,1000,0,0],
        [310,1,18.731507,1000,679,781],
        [312,11,107.284536,999,2,2],
        [355,1,72.460598,1000,12,14],
        [363,29,298.795469,1000,0,0],
        [384,12,273.696994,1000,0,0],
        [394,0,44.489158,1000,196,194],
        [461,14,144.390056,999,0,0],
        [485,0,62.669245,1000,44,45],
        [545,37,276.488951,999,0,0],
        [666,2,32.374808,1000,365,409],
        [704,16,207.958171,1000,2,1],
        [706,34,178.045022,1000,1,0],
        [958,0,25.417793,1000,412,425],
        [993,35,239.444358,1000,1,0],
        [1139,33,282.421726,1000,0,0],
        [1387,8,34.465145,1000,164,30],
        [1402,33,244.357141,1000,0,0],
        [1655,5,30.088566,1000,270,361],
        [1711,2,58.737755,1000,7,15],
    ]),
]

import pickle, io, struct
class DType:
    def __init__(self, code, *args):
        self.fmt = {"f8":"d","i8":"q","i4":"i","f4":"f","u8":"Q","u4":"I","b1":"?"}[code]
    def __setstate__(self,state):
        self.endian=state[1] if state[1] in ("<",">") else "="
class RecordArray:
    def __setstate__(self,state):
        version,self.shape,self.dtype,self.fortran,self.data = state
    def values(self):
        return [a for (a,) in struct.iter_unpack(self.dtype.endian+self.dtype.fmt,self.data)]
    def __iter__(self):return iter(self.values())
def scalar(dtype,b):
    return struct.unpack(dtype.endian+dtype.fmt,b)[0]
def blank(*args):
    return RecordArray()
class Records(pickle.Unpickler):
    def find_class(self,module,name):
        allow={("numpy","dtype"):DType,("numpy","ndarray"):RecordArray,
               ("numpy.core.multiarray","_reconstruct"):blank,("numpy.core.multiarray","scalar"):scalar}
        return allow[(module,name)]

def read_author_archive(directory):
    # Preserve only decimal numbers. The reader maps the four NumPy data
    # tags used in these fixed, hashed records onto local inert value types.
    for name, digest, expected in SOURCE_ROWS:
        path = directory/name/f"pulse_recon_no_sub_refined_{name}.pkl"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("author file hash differs: "+name)
        samples = Records(io.BytesIO(raw)).load()
        actual = []
        for key, row in samples.items():
            background = list(row["random_recon"]["x"])
            before = list(row["refined_OF_amps"])[0]
            after = row["refined_x_amp_sub"]
            actual.append([key,round(row["charge_after"]-row["charge_before"]),
                round(.708*abs(after),6),len(background),
                sum(abs(x)>=abs(after) for x in background),
                sum(abs(x)>=abs(before) for x in background)])
        assert actual == expected


def stats(rows):
    n = len(rows)
    top = sum(100*(1+j) <= m+1 for _,_,_,m,j,_ in rows)
    raw_top = sum(100*(1+k) <= m+1 for _,_,_,m,_,k in rows)
    mean_score = sum(1-j/m for _,_,_,m,j,_ in rows)/n
    return {"charge_trigger_count":n,"local_controls":sum(r[3] for r in rows),
        "top_one_percent_corrected":top,"top_one_percent_before_field_subtraction":raw_top,
        "fraction_beating_matched_window":round(mean_score,10),
        "fraction_before_field_subtraction":round(sum(1-k/m for _,_,_,m,_,k in rows)/n,10),
        "mixture_min_point_plug_in_if_null_half":round(2*mean_score-1,10),
        "global_null_markov_bound_if_exchangeable_within_each_event":round(.01*n/top,10)}


def compute():
    by_date = {date:stats(rows) for date,_,rows in SOURCE_ROWS}
    allrows = [r for _,_,rows in SOURCE_ROWS for r in rows]
    example = next(r for r in SOURCE_ROWS[1][2] if r[0]==249)
    assert len(allrows)==83 and 11+38+12+22==len(allrows)
    assert example == [249,4,205.048099,999,0,0]
    return {"source_revision":REV,"source_sha256":{n:h for n,h,_ in SOURCE_ROWS},
        "per_file":by_date,"first_three":stats(allrows[:-22]),"last_date":stats(allrows[-22:]),
        "all":stats(allrows),"same_file_249_charge_times_s":[74.45,96.6],
        "same_file_249_first_fit_row":example,"count_all_sphere_charge_changes_paper":257,
        "stored_summary_columns":["event_key","delta_Q_as_in_figure4","corrected_abs_px_MeV_per_c",
        "same_file_n","n_at_least_corrected","n_at_least_unsubtracted"],
        "rows":{name:rows for name,_,rows in SOURCE_ROWS}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--data-dir",type=Path,help="optional original revision's data directory")
    args=parser.parse_args()
    if args.data_dir:
        read_author_archive(args.data_dir)
    payload=json.dumps(compute(),sort_keys=True,indent=2)+"\n"
    out=HERE/"independent_results.json"
    if args.check:
        if out.read_text(encoding="utf-8")!=payload: raise SystemExit("independent results differ")
    else:
        out.write_text(payload,encoding="utf-8",newline="\n")
    print(hashlib.sha256(payload.encode()).hexdigest()[:12])

