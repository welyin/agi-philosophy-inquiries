"""Qiao et al. Figshare release. Optionally rebuild time-window sums from source XLSX."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
BOOK_SHA256 = "34148224fbe76fc67f909bb46d4ffbf2261f803523c156504ff8ee09e7053521"
SOURCE = "https://doi.org/10.6084/m9.figshare.28589732"
# Row sums for PQ1, PQ2, Pee. The split windows enable an endpoint-drift check.
WINDOWS = {
    "1b": (1,651,798,25,25, [7.607784431138,7.523353293414,.032634730539],
                           [7.732035928142,7.720359281436,.038023952096]),
    "1c": (2,651,798,25,25, [6.994610778446,7.624351297406,.061177644711],
                           [7.235429141718,7.964970059882,.061277445110]),
    "2a": (4,1200,1300,10,11,[4.274650698603,.039121756487,.020359281437],
                            [4.700598802396,.048303393214,.025748502994]),
    "2b": (5,1200,1300,10,11,[.029341317365,4.369461077845,.017165668663],
                            [.029341317365,4.734131736528,.018962075848]),
}


def verify_book(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=BOOK_SHA256:
        raise ValueError("Unexpected Figshare source SHA256")
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(path) as book:
        for fig,(sheet,lo,hi,n1,n2,s1,s2) in WINDOWS.items():
            root = ElementTree.fromstring(book.read(f"xl/worksheets/sheet{sheet}.xml"))
            points = []
            for row in root.findall(".//"+ns+"row")[1:]:
                values = [float(c.findtext(ns+"v")) for c in list(row)[:4]]
                if lo<=values[0]<=hi:
                    points.append(values[1:])
            assert len(points)==n1+n2, fig
            for observed, reference in [(points[:n1],s1),(points[n1:],s2)]:
                np.testing.assert_allclose(np.sum(observed,axis=0),reference,rtol=0,atol=3e-11)


def acceptance_free_ratio(table):
    a,b = table
    cross_gain = a[0]*b[1]/(a[1]*b[0])
    ratio = math.sqrt(cross_gain)
    return cross_gain, ratio/(1+ratio)


def round_vec(items):
    return [round(float(item),10) for item in items]


def calculate():
    channels = {}
    for fig, (_,_,_,n1,n2,s1,s2) in WINDOWS.items():
        channels[fig] = [(np.array(s1)+np.array(s2))/(n1+n2),np.array(s1)/n1,np.array(s2)/n2]
    first = [channels["1b"][0][:2], channels["1c"][0][:2]]
    cross, conditional_reflection = acceptance_free_ratio(first)
    # Symmetric mixing with any source and destination gain has the same cross ratio.
    r = conditional_reflection
    mixing = np.array([[r,1-r],[1-r,r]])
    gains = np.array(first)/mixing
    assert abs(np.linalg.det(gains)) < 2e-14
    # With path-dependent, passive losses an exactly 50:50 splitter reproduces the table.
    route_gains = np.array(first)/.5
    assert np.all((0<=route_gains)&(route_gains<=1))
    a,b = channels["2a"][0],channels["2b"][0]
    switch = np.array([a[0]-b[0], b[1]-a[1]])
    quantum = 6.62607015e-34*3.925e9
    return {"source":SOURCE,"sha256_source_workbook":BOOK_SHA256,
            "late_raw_window_means_PQ1_PQ2_Pee": {fig:round_vec(values[0]) for fig,values in channels.items()},
            "first_pass_cross_ratio":round(cross,10),
            "conditional_reflection_given_factorized_gains_and_symmetric_ports":round(conditional_reflection,10),
            "split_window_reflection_early_late":round_vec(acceptance_free_ratio([
                channels["1b"][k][:2],channels["1c"][k][:2]])[1] for k in (1,2)),
            "alternative_equal_split_path_dependent_passive_gains":[round_vec(row) for row in route_gains],
            "switch_Q1_from_b_to_a_Q2_from_a_to_b":round_vec(switch),
            "unconditioned_sum_PQ1_plus_PQ2_a_b":round_vec([sum(a[:2]),sum(b[:2])]),
            "quantum_at_3p925GHz_J":quantum, "quantum_micro_eV":round(quantum/1.602176634e-25,10),
            "nominal_switch_in_energy_units_J": [float(f"{x*quantum:.10g}") for x in switch],
            "Fig1b_late_double_floor_from_source":round(float(channels["1b"][0][2]),10)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--source-workbook", type=Path)
    args = cli.parse_args()
    if args.source_workbook:
        verify_book(args.source_workbook)
    raw = (json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    target = HERE/"independent_results.json"
    if args.check:
        if target.read_bytes()!=raw:
            raise SystemExit("2386 independent result mismatch")
    else:
        with target.open("xb") as out:
            out.write(raw)
    print("2386 independent PASS "+hashlib.sha256(raw).hexdigest()[:12])
