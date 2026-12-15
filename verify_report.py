"""Check paper counts, denominators and reference values against saved aggregates."""

import csv
from pathlib import Path

DATA = Path(__file__).resolve().parent / "results"


def read(file):
    with (DATA / file).open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def lookup(rows, **keys):
    result = [r for r in rows if all(r[k] == str(v) for k,v in keys.items())]
    if len(result) != 1:
        raise ValueError(f"Expected one row for {keys}, found {len(result)}")
    return result[0]


def count(row, key):
    return int(float(row[key]))


def compare_common():
    rows = read("common.csv")
    row = lookup(rows, scope="external", period="after_both")
    n, units, start, anchored, start_correct, anchored_correct = (
        count(row,key) for key in ("n","units","decide0","decide_live","pat0","pat_live")
    )
    assert (n,units,start,anchored,start_correct,anchored_correct)==(3001,146,1931,2396,1482,1765)
    new, new_correct = anchored-start, anchored_correct-start_correct
    assert (new,new_correct)==(count(row,"gained"),count(row,"gained_pat"))==(465,283)
    assert count(row,"lost")==count(row,"changed_decisions")==0
    assert start+new+count(row,"neither")==n
    for name,d,c in (("Record start",start,start_correct),("Signal-anchored",anchored,anchored_correct)):
        print(f"{name:16s} coverage {d/n:.1%}, conditional accuracy {c/d:.1%}, yield {c/n:.1%}")
    print(f"Additional decisions: {new_correct}/{new} correct ({new_correct/new:.1%})")


def compare_cohorts():
    names=("Barcelona","MIMIC","Queensland","EPIC","SIS")
    for filename,period in (("coverage.csv","after60"),("live_coverage.csv","after_timer")):
        rows=read(filename)
        query={"scope":"external","period":period}
        if filename=="coverage.csv":
            query["minimum"]=1
        total=lookup(rows,site="total",**query)
        parts=[lookup(rows,site=site,**query) for site in names]
        for key in ("pairs","units","measured","tied","decisive","correct","incorrect"):
            assert sum(count(r,key) for r in parts)==count(total,key)
        for r in [*parts,total]:
            assert count(r,"measured")==count(r,"decisive")+count(r,"tied")
            assert count(r,"decisive")==count(r,"correct")+count(r,"incorrect")
        if filename=="live_coverage.csv":
            assert count(total,"waited_units")==48
            assert count(total,"median_wait_if_late_s")==75
            assert count(total,"max_wait_s")==3741
            assert sum(count(r,"pairs") for r in parts[:2])==2337


def compare_barcelona():
    rows=read("bcn_accuracy.csv")
    curves=read("bcn_curves.csv")
    for method,acc,flips in (("aug",50.9,25.5),("relative",57.8,6.9),
                             ("res_aug",47.0,21.8),("res_relative",59.1,6.1),
                             ("analytic",60.0,14.6)):
        r=lookup(rows,sample="matched",method=method)
        assert (count(r,"pairs"),count(r,"units"))==(1474,98)
        assert (round(float(r["stress"]),1),round(float(r["flip"]),1))==(acc,flips)
        grid=[float(lookup(curves,sample="matched",method=method,ms=ms)["accuracy"])
              for ms in (-400,-200,-100,-50,0,50,100,200,400)]
        assert abs(sum(grid)/9-float(r["stress"]))<2e-6


if __name__=="__main__":
    compare_common()
    compare_cohorts()
    compare_barcelona()
    print("Report counts and Barcelona shift-grid averages agree with the released aggregates.")

