"""Render figures from the paper tables, with no fitting or video processing."""
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
BLUE, TEAL, GOLD, GREY = "#254c76", "#087e78", "#b15c22", "#8997a4"
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.titlelocation":"left", "axes.titleweight":"bold",
                     "axes.labelcolor":"#23354a", "svg.hashsalt":"exercise-paper", "pdf.fonttype":42})


def read(name):
    with (PAPER/"tables"/(name+".csv")).open(newline="") as source:
        return list(csv.DictReader(source))


def export(fig, name):
    for fmt in ("png","svg","pdf"):
        output = PAPER / "figures" / (name + "." + fmt)
        fig.savefig(output, dpi=320, bbox_inches="tight", pad_inches=.15)
        if fmt == "svg":
            lines = output.read_text(encoding="utf-8").splitlines()
            output.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def chart(title, size=(8.6,4)):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set_title(title, pad=14)
    return fig,ax


def diagram(name, title, nodes, edges, size):
    fig, ax = chart(title, size)
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    def boundary(a,b):
        x,y,w,h,*_ = nodes[a]
        dx,dy = nodes[b][0]-x,nodes[b][1]-y
        scale = min(w/(2*abs(dx)) if dx else np.inf, h/(2*abs(dy)) if dy else np.inf)
        return x+dx*scale,y+dy*scale
    for a,b in edges:
        ax.annotate("",xy=boundary(b,a),xytext=boundary(a,b),
                    arrowprops=dict(arrowstyle="-|>",color="#617388",lw=1.4,shrinkA=1,shrinkB=2))
    for x,y,w,h,label,color in nodes.values():
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.002,rounding_size=0.012",
                                    edgecolor=color,facecolor=color,alpha=.12))
        ax.text(x,y,label,ha="center",va="center",color="#122c40",fontsize=10)
    export(fig,name)


def diagrams():
    diagram("01_pipeline","From a video frame to a session summary", {
        "source":(.14,.86,.24,.14,"File or webcam\ntimestamped RGB",BLUE),
        "pose":(.50,.86,.26,.14,"MediaPipe Pose Lite\n2D + world landmarks",BLUE),
        "face":(.86,.86,.24,.14,"Calibrated pull-up\nface crop + chin",BLUE),
        "rf":(.16,.56,.29,.17,"Five raw 2D angles\nRandom Forest + voter",TEAL),
        "motion":(.51,.56,.28,.17,"Aspect-corrected geometry\n+ separate motion EMA",TEAL),
        "selection":(.16,.27,.27,.15,"Active exercise / Unknown\nor operator selection",TEAL),
        "count":(.51,.27,.26,.15,"Exercise-specific FSM\ncompleted cycle",TEAL),
        "form":(.86,.27,.24,.15,"Cycle evidence\n+ form verdict",TEAL),
        "end":(.86,.055,.24,.09,"HUD + session CSV",BLUE)},
        [("source","pose"),("pose","face"),("pose","rf"),("pose","motion"),("rf","selection"),
         ("selection","count"),("motion","count"),("count","form"),("face","form"),("motion","form"),("form","end")], (10,4.6))
    diagram("08_form_decision","When a completed movement receives a form verdict",{
        "event":(.19,.85,.32,.16,"No completed return\nContinue tracking without verdict",GREY),
        "cycle":(.68,.85,.48,.16,"Completed return → evaluate cycle evidence\nValid view, phase coverage, endpoints and peaks",BLUE),
        "gate":(.68,.58,.48,.15,"Sufficient cycle coverage and required\nstrict pull-up / twist evidence?",BLUE),
        "missing":(.17,.55,.25,.14,"No\nUNASSESSABLE",GREY),
        "rules":(.68,.36,.46,.13,"Yes → assess essential rules",BLUE),
        "bad":(.17,.11,.27,.14,"Essential rule violated\nBAD",GOLD),
        "uncertain":(.51,.11,.30,.14,"Essential evidence missing\nUNASSESSABLE",GREY),
        "good":(.85,.11,.26,.14,"All essential rules pass\nGOOD",TEAL)},
        [("cycle","gate"),("gate","missing"),("gate","rules"),("rules","bad"),("rules","uncertain"),("rules","good")],(9,4.6))


def classifier_figures():
    v=read("02_validation")
    fig,ax=chart("Model selection on 4,655 validation frames")
    x=np.arange(len(v))
    for offset,key,color,label in ((-.19,"accuracy",BLUE,"Accuracy"),(.19,"macro_F1",TEAL,"Macro-F1")):
        bars=ax.bar(x+offset,[100*float(r[key]) for r in v],.36,color=color,label=label)
        ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
    ax.set(xticks=x,xticklabels=[{"random_forest":"Random Forest","svm":"RBF SVM","knn":"5-NN"}[r["classifier"]] for r in v],ylim=(0,109),ylabel="Validation score (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncols=2)
    export(fig,"02_model_validation")
    rows=read("03_rf_test")
    fig,ax=chart("Selected forest on held-out frames")
    x=np.arange(len(rows))
    for dx,key,color in ((-.19,"precision",BLUE),(0,"recall",TEAL),(.19,"F1",GOLD)):
        ax.scatter(x+dx,[100*float(r[key]) for r in rows],s=55,color=color,label=key.capitalize(),zorder=3)
    ax.set(xticks=x,xticklabels=[r["exercise"] for r in rows],ylim=(88,101),ylabel="Test score (%)")
    ax.grid(axis="y",alpha=.2)
    ax.legend(loc="lower left",ncols=3)
    export(fig,"03_test_classes")
    rows=read("04_confusion")
    labels=list(rows[0])[1:]
    matrix=np.array([[int(r[k]) for k in labels] for r in rows])
    fig,ax=chart("Held-out confusion matrix · 4,655 frames",(7,5.4))
    image=ax.imshow(matrix,cmap="Blues",vmin=0)
    for (i,j),n in np.ndenumerate(matrix):
        ax.text(j,i,str(n),ha="center",va="center",color="white" if n>matrix.max()*.45 else "#132b40")
    ax.set(xticks=range(5),xticklabels=labels,yticks=range(5),yticklabels=labels,xlabel="Predicted exercise",ylabel="Actual exercise")
    ax.tick_params(axis="x",labelrotation=25)
    fig.colorbar(image,ax=ax,label="Frames",shrink=.8)
    export(fig,"04_test_confusion")
    rows=sorted(read("05_importance"),key=lambda r:float(r["normalized_mean_decrease_in_impurity"]))
    fig,ax=chart("Relative split importance in the trained forest")
    bars=ax.barh([r["feature"].replace("_Angle","") for r in rows],
                 [100*float(r["normalized_mean_decrease_in_impurity"]) for r in rows],color=TEAL)
    ax.bar_label(bars,fmt="%.2f%%",padding=5)
    ax.set(xlim=(0,38),xlabel="Normalized mean decrease in impurity (%)")
    export(fig,"05_rf_importance")


def video_figures():
    rows=read("06_video_results")
    classes=list(dict.fromkeys(r["exercise"] for r in rows))
    fig,ax=chart("Automatic exercise selection across source frames",(9,5))
    y=np.arange(len(classes))
    for dy,stage in ((-.19,"before"),(.19,"after")):
        group=[r for r in rows if r["mode"]=="automatic" and r["stage"]==stage]
        left=np.zeros(len(group))
        for key,label,color in (("matching_active_frames","Matches clip",TEAL),("unknown_frames","Unknown",GREY),("wrong_frames","Wrong active",GOLD)):
            values=np.array([100*int(r[key])/int(r["frames"]) for r in group])
            ax.barh(y+dy,values,.33,left=left,color=color,label=label if stage=="before" else None)
            left+=values
    ax.set(yticks=y,yticklabels=classes,xlim=(0,100),xlabel="All frames (%)   ·   Upper bar: baseline     Lower bar: final")
    ax.invert_yaxis()
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncols=3)
    export(fig,"06_auto_selection")
    fig,axes=plt.subplots(1,2,figsize=(9,4.1),sharey=True,layout="constrained")
    fig.suptitle("Verdicts on completed cycles in the final pipeline",fontweight="bold")
    for ax,mode in zip(axes,("manual","automatic")):
        group=[r for r in rows if r["mode"]==mode and r["stage"]=="after"]
        left=np.zeros(len(group))
        for key,color in (("good",TEAL),("bad",GOLD),("unassessable",GREY)):
            vals=[int(r[key]) for r in group]
            ax.barh(y,vals,left=left,color=color,label=key.upper());left+=vals
        for i,n in enumerate(left):ax.text(n+.7,i,str(int(n)),va="center",fontsize=9)
        ax.set(yticks=y,yticklabels=classes,xlim=(0,58),xlabel="Completed cycles",title=mode.capitalize())
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper left",bbox_to_anchor=(0,-.2),ncols=3,fontsize=9)
    export(fig,"07_video_verdicts")


if __name__ == "__main__":
    diagrams()
    classifier_figures()
    video_figures()
