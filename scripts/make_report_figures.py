"""Create compact, consistent report charts from the saved CES results."""

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "scripts"))
from run_price_sensitivity import CONCEPTS, LABELS
from turnout_models import compare_turnout_models

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
results = root / "results"
teal, navy, orange, gray = "#087e8b", "#3e5386", "#b76a36", "#a3aab2"
colors = [teal, orange, navy]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.titleweight": "bold", "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#aebac2",
    "text.color": "#243443", "axes.labelcolor": "#243443",
    "xtick.color": "#243443", "ytick.color": "#243443",
})


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=300, facecolor="white")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#e3e8ec", linewidth=.6)
    ax.set_axisbelow(True)


frontier = pd.read_csv(results / "budget-10/budget-frontier.csv")
schedule_labels = ["Equal costs", "Voting information costs more", "Income and housing cost more"]
schedule_groups = list(frontier.groupby("schedule", sort=False))

# Model specification comparison.
groups = json.loads((root / "data/predictor_groups.json").read_text())
df = pd.read_csv(root / "data/clean_modeling_data.csv")
train = df.loc[df.split.eq("train")]
predictors = [c for group in ("age", "faminc", "no_vote_2020") for c in groups[group]]
models, _ = compare_turnout_models(train, "voted", "intent", predictors, fold_column="fold")
models = models.set_index("model").loc[["baseline", "pooled", "separate"]]
fig, axes = plt.subplots(1, 3, figsize=(7.4, 1.65), layout="constrained", sharey=True)
for ax, metric, title, fmt in zip(axes, ["cv_log_loss", "aic", "bic"],
                                ["Validation log loss", "AIC", "BIC"], [".5f", ",.1f", ",.1f"]):
    values = models[metric].to_numpy()
    ax.scatter(values, range(3), c=[gray, teal, navy], s=32, zorder=3)
    span = max(values) - min(values)
    ax.set_xlim(min(values)-.10*span, max(values)+.45*span)
    for y, value in enumerate(values):
        ax.annotate(format(value, fmt), (value, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_title(title)
    ax.set_yticks(range(3), ["Intention only", "Pooled", "Separate"])
    ax.set_ylim(2.55, -.55)
    ax.xaxis.set_major_locator(MaxNLocator(3))
    grid(ax, "x")
save(fig, "01-model-comparison")

# Budget frontier and diminishing marginal gains.
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 2.15), layout="constrained")
for (_, rows), label, color in zip(schedule_groups, schedule_labels, colors):
    ax.plot(rows.budget, rows.cv_log_loss, "o-", ms=3, lw=1.4, color=color, label=label)
    bx.plot(rows.budget, rows.marginal_gain, "o-", ms=3, lw=1.4, color=color)
for a in (ax,bx):
    a.axvline(7, ls="--", color=gray, linewidth=.9)
    a.set(xlabel="Budget (cost units)", xticks=[0,2,4,6,7,8,10])
    grid(a)
ax.set(title="Best affordable model",ylabel="Validation log loss")
bx.set(title="Marginal gain",ylabel="Reduction in log loss")
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
save(fig, "02-budget-frontier")

# Selected variables, ordered by conceptual groups.
keys = [key for members in CONCEPTS.values() for key in members]
fig, axes = plt.subplots(1,3,figsize=(7.4,3.15),sharey=True,layout="constrained")
for ax,(_,rows),label in zip(axes,schedule_groups,["Equal costs","Voting info costs more","Household info costs more"]):
    selected = [set(x.split(" + ")) for x in rows.predictors]
    matrix = np.array([[key in subset for subset in selected] for key in keys])
    ax.imshow(matrix,aspect="auto",vmin=0,vmax=1,cmap=ListedColormap(["#edf1f4",teal]))
    ax.add_patch(Rectangle((6.5,-.5),1,len(keys),fill=False,edgecolor=orange,lw=1.1))
    for boundary in np.cumsum([len(x) for x in CONCEPTS.values()])[:-1]:
        ax.axhline(boundary-.5,color="white",lw=1)
    ax.set(xticks=[0,2,4,6,7,8,10],xlabel="Budget",title=label,yticks=range(len(keys)),yticklabels=[LABELS[k] for k in keys])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
fig.legend(handles=[Patch(color=teal,label="Selected"),Patch(facecolor="none",edgecolor=orange,label="Budget 7")],
           loc="outside lower center",ncols=2,frameon=False)
save(fig,"03-predictor-selection")

# Price sensitivity: split 16 individual rows into two readable columns.
prices = pd.read_csv(results/"sensitivity-budget-7/price-sensitivity.csv")
changes = prices.loc[prices.price_per_affected_predictor.gt(1)]
def price_matrix(kind):
    return changes.loc[changes.type.eq(kind)].pivot(index="price_raised_for",columns="price_per_affected_predictor",values="extra_log_loss_vs_equal_cost").sort_values(3,ascending=False)
individual, concept = price_matrix("Individual"), price_matrix("Conceptual")
fig, axes = plt.subplots(1,3,figsize=(7.4,2.65),layout="constrained",gridspec_kw={"width_ratios":[1,1,1.15]})
norm = Normalize(0, max(changes.extra_log_loss_vs_equal_cost))
for ax, data, title in zip(axes,[individual.iloc[:8],individual.iloc[8:],concept],["Individual predictors","Individual (continued)","Conceptual groups"]):
    im=ax.imshow(data,aspect="auto",cmap="Blues",norm=norm)
    ax.set(xticks=[0,1],xticklabels=["2","3"],yticks=range(len(data)),yticklabels=[x.replace("Socioeconomic and household","Socioeconomic / household").replace("Political orientation and engagement","Political orientation").replace("Voting history and registration","Voting / registration") for x in data.index],title=title,xlabel="Price (units)")
    for i,j in np.ndindex(data.shape):
        value=data.iloc[i,j]
        ax.text(j,i,f"{value:.4f}",ha="center",va="center",fontsize=7,color="white" if norm(value)>.6 else "#243443")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
fig.colorbar(im,ax=axes,shrink=.65,label="Extra log loss")
save(fig,"04-price-sensitivity")

# Nested validation.
nested=pd.read_csv(results/"nested-budget-stability/outer-results.csv")
frequency=pd.read_csv(results/"nested-budget-stability/predictor-frequency.csv").query("selected_folds > 0").sort_values(["selected_folds","predictor_group"])
fig,axes=plt.subplots(1,3,figsize=(7.4,2.5),layout="constrained",gridspec_kw={"width_ratios":[.85,1,1.6]})
a,b,c=axes
folds=nested.outer_fold+1
a.bar(folds,nested.selected_budget,color=teal,width=.65)
a.set(title="Selected budget",xlabel="Outer fold",xticks=folds,ylim=(0,10))
b.bar(folds,nested.extra_outer_log_loss,color=np.where(nested.within_tolerance,teal,orange),width=.65)
b.axhline(.003,ls="--",color=navy,lw=1,label="0.003 tolerance")
b.legend(frameon=False,loc="upper center")
b.set(title="Outer validation gap",xlabel="Outer fold",xticks=folds,ylim=(0,.0064))
c.barh([LABELS[g] for g in frequency.predictor_group],frequency.selected_folds,color=navy,height=.65)
c.set(title="Predictor frequency",xlabel="Folds selected",xticks=range(6),xlim=(0,5.3))
for ax in (a,b): grid(ax)
grid(c,"x")
save(fig,"05-nested-validation")

# Compact held-out result.
test=pd.read_csv(results/"final-evaluation/test-contrasts.csv").query("intention == 'Overall'")
fig,axes=plt.subplots(1,2,figsize=(7.4,1.65),sharey=True,layout="constrained")
for ax,(_,row) in zip(axes,test.iterrows()):
    values=row[["Intention only","Budget 7","Budget 10"]].to_numpy(dtype=float)
    ax.scatter(values,range(3),c=[gray,teal,navy],s=35,zorder=3)
    ax.set(yticks=range(3),yticklabels=["Intention only","Budget 7","Budget 10"],ylim=(2.5,-.5),
           xlim=(.24,.278),title="Unweighted test" if row.analysis=="Unweighted" else "Survey-weighted test",xlabel="Test log loss")
    for y,value in enumerate(values):
        ax.annotate(f"{value:.5f}",(value,y),xytext=(6,0),textcoords="offset points",va="center",fontsize=7)
    grid(ax,"x")
save(fig,"06-final-test")

# Compact figures used in the final report.
cache = pd.read_csv(results / "sensitivity-budget-7/subset-scores.csv")
scores = {frozenset(json.loads(row.subset)): row.cv_log_loss for row in cache.itertuples()}
baseline = scores[frozenset()]
individual = sorted(
    [(LABELS[key], baseline - scores[frozenset([key])]) for key in LABELS],
    key=lambda row: row[1], reverse=True,
)[:10]
short = {"Socioeconomic and household": "Socioeconomic / household",
         "Voting history and registration": "Voting / registration",
         "Political orientation and engagement": "Political / engagement"}
conceptual = sorted(
    [(f"{short.get(name, name)} ({len(keys)})", baseline - scores[frozenset(keys)])
     for name, keys in CONCEPTS.items()],
    key=lambda row: row[1], reverse=True,
)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.55), layout="constrained")
for ax, rows, title, color in zip(
    axes, [individual, conceptual], ["Top 10 individual predictors", "Conceptual groups (size)"], [teal, navy]
):
    labels, values = zip(*rows)
    bars = ax.barh(labels, values, color=color, height=.64)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=7)
    ax.set(xlim=(0, .0215), xlabel="Reduction in CV log loss", title=title)
    ax.tick_params(axis="y", length=0)
    grid(ax, "x")
save(fig, "01-individual-and-group-ranking")

fig, axes = plt.subplots(1, 2, figsize=(7.4, 1.65), sharex=True, layout="constrained")
for ax, rows in zip(axes, [individual[:5], individual[5:]]):
    labels, values = zip(*rows)
    bars = ax.barh(labels, values, color=[teal if name in ("Family income", "2020 voting history", "Homeownership")
                                        else "#9badba" for name in labels], height=.65)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=7)
    ax.set(xlim=(0, .0094), xticks=[0,.002,.004,.006,.008], xlabel="Reduction in CV log loss")
    grid(ax,"x")
    ax.tick_params(axis="y", length=0)
fig.suptitle("Top 10 individual predictors beyond intention", fontsize=10, weight="bold")
save(fig, "01-top-ten-predictors")

changed = prices.loc[prices.price_per_affected_predictor.eq(3) & prices.extra_log_loss_vs_equal_cost.gt(1e-12)]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.05), layout="constrained")
for ax, kind, title, color in zip(axes, ["Individual", "Conceptual"], ["Individual predictors", "Conceptual groups"], [teal, navy]):
    rows = changed.loc[changed.type.eq(kind)].sort_values("extra_log_loss_vs_equal_cost")
    bars = ax.barh(rows.price_raised_for.replace(short), rows.extra_log_loss_vs_equal_cost, color=color, height=.65)
    ax.bar_label(bars, fmt="%.5f", padding=3, fontsize=7)
    ax.set(xlim=(0,.00368), xticks=[0,.001,.002,.003], xlabel="Extra CV log loss", title=title)
    grid(ax,"x")
fig.suptitle("Effect of tripling prices at fixed budget 7", fontsize=10, weight="bold")
save(fig, "04-price-sensitivity-compact")

fig, (a,b,c) = plt.subplots(1, 3, figsize=(7.4, 2.35), layout="constrained",
                              gridspec_kw={"width_ratios":[.85,1,1.65]})
bars = a.bar(folds, nested.selected_budget, color=teal, width=.65)
a.bar_label(bars, fontsize=7, padding=2)
a.set(title="Selected budget", xlabel="Outer fold", xticks=folds, ylim=(0,10))
b.bar(folds, nested.extra_outer_log_loss, color=navy, width=.65)
mean = np.average(nested.extra_outer_log_loss, weights=nested.n_validation)
b.axhline(mean, ls="--", color=orange, lw=1, label=f"Mean {mean:.4f}")
b.legend(loc="upper center", frameon=False, fontsize=7)
b.set(title="Gap vs. budget 10", xlabel="Outer fold", xticks=folds, ylim=(0,.0065), ylabel="Extra CV log loss")
c.barh([LABELS[key] for key in frequency.predictor_group], frequency.selected_folds, color=teal, height=.65)
c.set(title="Predictor selection frequency", xlabel="Outer folds selected", xticks=range(6), xlim=(0,5.2))
for ax in (a,b): grid(ax)
grid(c,"x")
save(fig, "05-nested-stability-compact")
