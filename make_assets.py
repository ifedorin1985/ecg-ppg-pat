"""Present saved aggregate estimates. No waveform processing or model evaluation."""
from pathlib import Path
import csv
from plot_figures import barcelona_figure, outcome_figure, protocol_figure

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
TABLE = ROOT / "tables"
TABLE.mkdir(exist_ok=True)
SITE = {"Barcelona": "Barcelona", "MIMIC": "MIMIC", "Queensland": "Queensland",
        "EPIC": "MOVER EPIC", "SIS": "MOVER SIS", "total": "All cohorts"}
COHORTS = list(SITE)[:-1]


def select(file, **query):
    with (DATA / file).open(newline="", encoding="utf-8-sig") as handle:
        return [row for row in csv.DictReader(handle)
                if all(row[key] == str(value) for key, value in query.items())]


def one(file, **query):
    rows = select(file, **query)
    if len(rows) != 1:
        raise ValueError(f"{file}: {query} gives {len(rows)} rows")
    return rows[0]


def count(row, key):
    return int(float(row[key]))


def number(value):
    return f"{int(float(value)):,}".replace(",", r"{,}")


def percent(row, key):
    return f"{float(row[key]):.1f}" if row[key] else "---"


def ratio(numerator, denominator):
    return f"{100*numerator/denominator:.1f}"


def dump(name, rows):
    (TABLE / (name + ".tex")).write_text(
        "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows) + "\n" + r"\bottomrule" + "\n", encoding="utf-8")


def main(site="total", minimum=1, period="after60", scope="external"):
    return one("coverage.csv",scope=scope,period=period,minimum=minimum,site=site)


def live(site="total", period="after_timer", scope="external"):
    return one("live_coverage.csv",scope=scope,period=period,site=site)


same = one("common.csv", scope="external", period="after_both")
N, D0, DL, C0, CL = [count(same, key) for key in ("n","decide0","decide_live","pat0","pat_live")]
assert (N, D0, DL, C0, CL) == (3001, 1931, 2396, 1482, 1765)
assert count(same, "lost") == count(same, "changed_decisions") == 0
assert DL - D0 == count(same, "gained") and CL - C0 == count(same, "gained_pat")


def outcomes(row):
    p,d,c = [count(row,key) for key in ("pairs","decisive","correct")]
    return number(p), number(row["measured"]), f"{number(d)} ({ratio(d,p)})", f"{number(c)}/{number(d)} ({ratio(c,d)})", ratio(c,p)


def make_tables():
    dump("cohorts", ((SITE[s],unit,number(a["units"]),number(a["pairs"]),number(a["local_measured"]))
        for s,unit in zip(COHORTS,("Recording","Patient","Case","Patient","Operation")) for a in [main(s,period="all")]))
    dump("protocols",[(name,*outcomes(row)) for name,row in (("Record start",main()),("Signal-anchored start",live()))])
    dump("common",[(name,number(d),ratio(d,N),f"{number(c)}/{number(d)}",ratio(c,d),ratio(c,N))
        for name,d,c in (("Record start",D0,C0),("Signal-anchored start",DL,CL))])
    dump("site_outcomes", ((SITE[s],outcomes(a)[0],outcomes(a)[2],percent(a,"pat_dec"),
        outcomes(b)[0],outcomes(b)[2],percent(b,"pat_dec"),number(b["waited_units"]),number(b["median_wait_if_late_s"]))
        for s in SITE for a,b in [(main(s),live(s))]))
    variants=[("One usable block",main()),("Three usable blocks",main(minimum=3)),
        ("One block with correlation retry",one("retry_coverage.csv",scope="external",period="after60",site="total")),
        ("Signal-anchored start",live())]
    dump("ablations",((name,*(number(row[k]) for k in ("pairs","fitted_units","measured","decisive")),percent(row,"pat_dec"))
        for name,row in variants))
    rows=[]
    for file,period,name in (("intervals.csv","after60","Record start"),("live_intervals.csv","after_timer","Signal-anchored")):
        for weight,title,subset,metric in (
            ("pairs","PAT vs CNN","decisive","CNN-PAT"),("pairs","PAT vs ResNet1D","decisive","ResNet-PAT"),
            ("units","PAT vs analytic correlation","decisive","CC-PAT"),
            ("units","ResNet1D vs correlation fallback","all","hybrid_ResNet-hybrid_CC"),
            ("pairs","ResNet1D vs correlation fallback","all","hybrid_ResNet-hybrid_CC")):
            row=one(file,scope="external",period=period,site="total",subset=subset,weighting=weight,metric=metric)
            est,lo,hi=(float(row[k]) for k in ("estimate","low","high"))
            if title.startswith("PAT"):
                est,lo,hi=-est,-hi,-lo
            rows.append((name,title,weight.capitalize(),number(row["n"]),"$%+.1f$"%est, r"$[%.1f,\,%.1f]$"%(lo,hi)))
    dump("intervals",rows)

    blocks = [
        ("Decisive PAT pairs", "decisive", (("Landmark PAT","PAT"),("Analytic correlation","CC"),
            ("Relative CNN","CNN"),("Relative ResNet1D","ResNet"))),
        ("All eligible pairs", "all", (("Analytic correlation alone","CC"),("Relative ResNet1D alone","ResNet"),
            ("PAT + analytic correlation","hybrid_CC"),("PAT + Relative ResNet1D","hybrid_ResNet")))]
    rates = []
    for sample, subset, choices in blocks:
        for index, (name, key) in enumerate(choices):
            base = one("intervals.csv",scope="external",period="after60",site="total",subset=subset,weighting="pairs",metric=key)
            anchored = one("live_intervals.csv",scope="external",period="after_timer",site="total",subset=subset,weighting="pairs",metric=key)
            rates.append((sample if index == 0 else "", name, percent(base,"estimate"), percent(anchored,"estimate")))
    dump("comparator_rates",rates)

    dump("double_failure",((SITE[s],number(a["pairs"]),number(a["measured"]),number(a["decisive"]),
        number(b["measured"]),number(b["decisive"])) for s in SITE
        for a,b in [(main(s,period="all",scope="hard"), live(s,period="all",scope="hard"))]))
    methods={"fusion":"Fusion (timing removed)","analytic":"Analytic correlation","aug":"CNN + shift augmentation",
        "relative":"CNN + relative profiles","relative_nce":"CNN + relative profiles + contrastive loss",
        "aug_target":"CNN + augmentation, local center","res_aug":"ResNet1D + shift augmentation",
        "res_relative":"ResNet1D + relative profiles","res_aug_target":"ResNet1D + augmentation, local center",
        "manual":"Landmark PAT, local center"}
    dump("barcelona",((name,*(percent(row,k) for k in ("clean","stress","flip","original","shared50","opposite50")))
        for key,name in methods.items() for row in [one("bcn_accuracy.csv", sample="matched", method=key)]))
    old=select("old_accuracy.csv",sample="matched")
    rows=[]
    for s in COHORTS[1:]:
        subset=[row for row in old if row["dataset"] in (s,SITE[s])]
        if not subset:
            continue
        lookup={row["method"]:row for row in subset}
        rows.append((SITE[s],subset[0]["units"],number(subset[0]["pairs"]),
            *(percent(lookup[k],"stress") for k in ("analytic","aug","relative","res_aug","res_relative")),
            percent(lookup["manual"],"original")))
    assert len(rows)==4, [row["dataset"] for row in old]
    dump("other_cohorts",rows)



if __name__ == "__main__":
    make_tables()
    protocol_figure()
    outcome_figure()
    barcelona_figure()
    print("Verified matched counts and built three vector figures and ten tables.")
