"""Join dated PRN assignments and same-day NAVCEN active clock classes."""

import argparse
from datetime import date, datetime, timedelta
import hashlib
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent


def instant(stamp):
    if stamp == "0000:000:00000":
        return datetime.max
    year, doy, seconds = map(int, stamp.split(":"))
    return datetime(year, 1, 1) + timedelta(days=doy-1, seconds=seconds)


def source_text(path, metadata):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == metadata["sha256"], path
    return raw.decode("ascii", errors="replace")


def read_advisory(text, day):
    section = text.split("2. CURRENT ADVISORIES")[0]
    month = ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"]
    assert re.search(r"SUBJ:\s+GPS STATUS\s+" + f"{day.day:02} {month[day.month-1]} {day.year}", section)
    result = {}
    pending = None
    for line in section.splitlines():
        if match := re.search(r"BLOCK [IVX]+\s*:\s*PRNS\s+(.+)$", line):
            assert pending is None
            pending = [f"G{int(n):02}" for n in match[1].split(",")]
        if match := re.match(r"\s*CLOCK\s*:\s*(.+)$", line):
            clock = [name.strip() for name in match[1].split(",")]
            assert pending is not None and len(pending) == len(clock)
            assert set(clock) <= {"CS","RB"} and not (set(pending) & result.keys())
            result.update(zip(pending,clock))
            pending = None
    assert pending is None
    return result


def calculate(meta, sinex=None, advisories=None):
    igs = meta["igs"]
    if sinex:
        text = source_text(sinex, igs)
        assert f"release {igs['release']}" in text
        for name in ("identifier", "prn"):
            section = text.split("+SATELLITE/"+name.upper(),1)[1].split("-SATELLITE/"+name.upper(),1)[0]
            records = [line.split()[:4] for line in section.splitlines() if line.startswith(" G")]
            assert all(rec in records for rec in igs[name])
    block = {r[0]: r[3] for r in igs["identifier"]}
    result = []
    for i, item in enumerate(meta["advisories"]):
        day = date.fromisoformat(item["date"])
        if advisories:
            all_clocks = read_advisory(source_text(advisories[i],item),day)
            assert all(all_clocks[k] == v for k,v in item["clock_by_prn"].items())
        start = datetime.combine(day,datetime.min.time())
        for prn in ("G01","G10","G30"):
            # Both observations are strictly inside the interval even with a 1-day margin.
            matches = [svn for svn,lo,hi,p in igs["prn"] if p == prn and
                       instant(lo) < start - timedelta(days=1) and start + timedelta(days=1) < instant(hi)]
            assert len(matches) == 1
            svn = matches[0]
            result.append({"day":item["date"], "PRN":prn, "SVN":svn, "block":block[svn],
                           "reported_active_clock":item["clock_by_prn"][prn]})
    return result


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("--check",action="store_true")
    cmd.add_argument("--write",action="store_true")
    cmd.add_argument("--raw",nargs=3,type=Path,metavar=("SINEX","OA_2016","OA_2021"))
    args = cmd.parse_args()
    data = json.loads((HERE/"satellite_metadata.json").read_text("utf-8"))
    paths = args.raw or [None,None,None]
    new = calculate(data,paths[0],paths[1:] if args.raw else None)
    saved = HERE/"satellite_metadata_results.json"
    if args.write:
        saved.write_text(json.dumps(new,indent=2)+"\n",encoding="utf-8")
    else:
        assert new == json.loads(saved.read_text("utf-8"))
    print("3043 satellite metadata OK; 6 dated records")
