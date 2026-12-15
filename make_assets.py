"""Present saved aggregate estimates. No waveform processing or model evaluation."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA, FIG, TABLE = [ROOT / p for p in ("results", "figures", "tables")]
for directory in (FIG, TABLE):
    directory.mkdir(exist_ok=True)
INK, MUTED, TEAL, ORANGE, GREY, BLUE = "#10283D", "#4B6273", "#126D67", "#A74623", "#DCE5EA", "#376C9B"
SITE = {"Barcelona": "Barcelona", "MIMIC": "MIMIC", "Queensland": "Queensland",
        "EPIC": "MOVER EPIC", "SIS": "MOVER SIS", "total": "All cohorts"}
COHORTS = list(SITE)[:-1]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.4, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": GREY, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.right": False, "axes.spines.top": False, "pdf.fonttype": 42, "ps.fonttype": 42})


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


def save(fig, stem):
    fig.savefig(FIG / (stem + ".pdf"))
    fig.savefig(FIG / (stem + ".png"), dpi=280)
    plt.close(fig)


def label(ax, letter, title):
    ax.set_title(letter + "  " + title, loc="left", fontsize=10.5, fontweight="bold", pad=7)


def horizontal_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GREY, linewidth=.65)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="both", length=0)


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


def protocol_figure():
    fig=plt.figure(figsize=(7,2.52))
    ax=fig.add_axes([.015,.07,.97,.9])
    ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")
    ax.text(0,95,"A  Two rules for starting the same 60 s calibration",fontsize=10.5,fontweight="bold")
    left,signal,width,y=27,41,26,73
    ax.plot([left,96],[y,y],lw=1.3,color=MUTED)
    for pos in (left,signal,96):
        ax.plot([pos,pos],[y-2,y+2],color=MUTED,lw=1)
    ax.text(left-1,y+7,"Record start",ha="right",fontsize=8)
    ax.text(signal+1,y+5,"First finite, nonconstant\nECG + PPG block",ha="left",fontsize=8)
    for yy,start,tag,color in [(59,left,"Record start",BLUE),(43,signal,"Signal-anchored",TEAL)]:
        ax.add_patch(Rectangle((start,yy-4),width,8,facecolor=color,edgecolor="none"))
        ax.text(0,yy,tag,va="center",fontweight="bold",color=color)
        for dx in np.linspace(0,width,7)[1:-1]:
            ax.plot([start+dx,start+dx],[yy-4,yy+4],lw=.7,color="white")
        ax.add_patch(FancyArrowPatch((start+width+1,yy),(95,yy),arrowstyle="-|>",
            mutation_scale=10,color=color,linewidth=1))
    ax.text(95,65,"Freeze one search center",fontsize=8,ha="right")
    ax.text(0,27,"B  Compare two later windows",fontsize=10.5,fontweight="bold")
    ax.text(0,13,"ECG + PPG",fontweight="bold",color=TEAL)
    ax.text(19,13,"Median R-to-upstroke delay in each window",fontsize=8)
    ax.text(97,13,"Shorter delay predicts higher pulse pressure",ha="right",fontsize=8)
    ax.text(0,3,"Arterial line",fontweight="bold",color=ORANGE)
    ax.text(19,3,"Select pairs with a verified change",fontsize=8)
    ax.text(97,3,"Establish reference direction",ha="right",fontsize=8)
    save(fig,"protocol")


def outcome_figure():
    fig=plt.figure(figsize=(7,4.48))
    gs=fig.add_gridspec(2,2,height_ratios=[.92,1],width_ratios=[1,1.04],left=.19,right=.98,
        top=.93,bottom=.14,wspace=.64,hspace=.73)
    ax=fig.add_subplot(gs[0,:])
    label(ax,"A","Outcomes on the same 3,001 pairs")
    for y,d,c in ((1,D0,C0),(0,DL,CL)):
        left=0
        for n,color,txt,fg in ((c,TEAL,"Correct","white"),(d-c,ORANGE,"Incorrect","white"),(N-d,GREY,"No direction",INK)):
            w=100*n/N
            ax.barh(y,w,left=left,height=.59,color=color)
            ax.text(left+w/2,y,f"{n:,}\n{txt}",ha="center",va="center",color=fg,fontsize=8)
            left+=w
    ax.set_yticks([1,0],["Record start","Signal-anchored"])
    ax.set_xlim(0,100); ax.set_xlabel("Share of all pairs (%)")
    ax.tick_params(length=0); ax.spines[["bottom","left"]].set_visible(False)
    ax=fig.add_subplot(gs[1,0])
    label(ax,"B","Conditional accuracy")
    rates=[100*C0/D0,100*CL/DL,100*(CL-C0)/(DL-D0)]
    ax.barh([2,1,0],rates,color=[BLUE,TEAL,ORANGE],height=.48)
    for y,r in zip([2,1,0],rates):
        ax.text(r+1.2,y,f"{r:.1f}%",va="center",fontsize=8)
    ax.set_yticks([2,1,0],["Record start","Signal-anchored","New answers only"])
    ax.set_xlim(0,100); ax.set_xticks([0,25,50,75,100]); horizontal_grid(ax)
    ax=fig.add_subplot(gs[1,1])
    label(ax,"C","Wait before calibration")
    rows=[live(s) for s in COHORTS]
    ys=np.arange(len(rows))[::-1]
    ticks=[float(row["median_wait_if_late_s"])/60 for row in rows]
    ax.hlines(ys,0,ticks,lw=2,color=GREY); ax.scatter(ticks,ys,c=TEAL,s=23,zorder=3)
    for y,m,row in zip(ys,ticks,rows):
        ax.text(m+.65,y,f'{row["waited_units"]}/{row["units"]}',va="center",fontsize=7.4)
    ax.set_yticks(ys,[SITE[s] for s in COHORTS])
    ax.set_xlim(-.6,37); ax.set_xticks([0,10,20,30]); ax.set_xlabel("Median additional wait (min)")
    horizontal_grid(ax)
    fig.text(.19,.025,"Wait is summarised among delayed units. Labels give delayed / total units.",color=MUTED,fontsize=7.5)
    save(fig,"pat_outcomes")


def barcelona_figure():
    fig=plt.figure(figsize=(7,3.24))
    gs=fig.add_gridspec(2,2,width_ratios=[1.2,1],left=.11,right=.965,bottom=.21,top=.89,hspace=.55,wspace=.52)
    axes=[fig.add_subplot(gs[i,0]) for i in range(2)]
    for i,ax in enumerate(axes):
        keys=[("relative","aug"),("res_relative","res_aug")][i]
        label(ax,"AB"[i],["CNN","ResNet1D"][i]+" on the shift grid")
        for key,col,ls in [(keys[0],TEAL,"-"),(keys[1],ORANGE,"--"),("analytic",BLUE,":")]:
            rows=sorted(select("bcn_curves.csv",sample="matched",method=key),key=lambda row:int(row["ms"]))
            ax.plot([int(r["ms"]) for r in rows],[float(r["accuracy"]) for r in rows],
                color=col,linestyle=ls,lw=1.45,marker="o",ms=2.6)
        ax.axhline(50,color=MUTED,lw=.55,alpha=.6)
        ax.set_ylim(40,68); ax.set_xlim(-425,425); ax.set_yticks([40,50,60])
        ax.set_xticks([-400,-200,0,200,400]); ax.set_ylabel("Accuracy (%)")
        if i==0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Shared ECG offset (ms)")
    ax=fig.add_subplot(gs[:,1])
    label(ax,"C","Decision flips")
    for y,key,color in [(4,"aug",ORANGE),(3,"relative",TEAL),(1,"res_aug",ORANGE),(0,"res_relative",TEAL)]:
        row=one("bcn_accuracy.csv",sample="matched",method=key)
        f,l,h=[float(row[k]) for k in ("flip","flip_lo","flip_hi")]
        ax.errorbar(f,y,xerr=[[f-l],[h-f]],fmt="o",color=color,ms=4,lw=1.6,capsize=2.5)
        ax.text(h+.75,y,f"{f:.1f}%",va="center",fontsize=8)
    ax.set_yticks([4,3,1,0],["CNN Aug.","CNN Rel.","ResNet Aug.","ResNet Rel."])
    ax.set_xlim(0,37); ax.set_ylim(-.7,4.7); ax.set_xticks([0,10,20,30])
    ax.set_xlabel("Direction changes (%)"); horizontal_grid(ax)
    handles=[Line2D([0],[0],color=c,linestyle=l,label=s) for c,l,s in
        ((TEAL,"-","Relative profiles"),(ORANGE,"--","Shift augmentation"),(BLUE,":","Analytic correlation"))]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.52,.005),ncol=3,frameon=False,fontsize=8)
    save(fig,"barcelona")


if __name__=="__main__":
    make_tables()
    protocol_figure()
    outcome_figure()
    barcelona_figure()
    print("Verified matched counts and built three vector figures and ten tables.")

