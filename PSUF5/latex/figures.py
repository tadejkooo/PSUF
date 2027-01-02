"""Slike za poročilo PSUF5. Uporabimo rezultate obeh zvezkov."""
from pathlib import Path
import csv
import json
import sys
import shutil

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
P = ROOT.parent / "python"
A = ROOT / "imgs"
L = A / "local"
L.mkdir(parents=True, exist_ok=True)
T = P / "trained_models"
D = ROOT.parent / "data/processed"
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": .55, "axes.axisbelow": True})
colors = ["tab:blue", "tab:orange", "tab:green"]

def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=.04, dpi=210)
    plt.close(fig)

def readcsv(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))

def learning(files, labels, styles, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.75), layout="constrained")
    for folder,label,(color,ls) in zip(files,labels,styles):
        auc = np.load(folder / "AUCS.npy")
        loss = np.load(folder / "LOSSES.npy")
        epochs = np.arange(1, len(loss)+1)
        a.semilogy(epochs,loss,ls,color=color,label=label,lw=1.8)
        b.plot(epochs,auc,ls,color=color,lw=1.8)
        b.plot(auc.argmax()+1,auc.max(),marker='o',ms=6,color=color)
    for ax in (a,b):
        ax.set(xticks=[1,4,8,12,16,20],xlabel="Število epoh",xlim=(.65,20.35))
    a.set_ylabel("Funkcija izgube na učni množici")
    b.set_ylabel("AUC na validacijski množici")
    a.legend(fontsize=9.4)
    save(fig,path)

def aggregate():
    learning([T/"cnn20_20261228_153633_616223"]+[T/"cnn_grid20"/k for k in "BCD"],
             [r"A  $\eta_0=0.0002,\ \lambda=10^{-4}$", r"B  $\eta_0=0.0002,\ \lambda=10^{-3}$",
              r"C  $\eta_0=0.001,\ \lambda=10^{-4}$", r"D  $\eta_0=0.001,\ \lambda=10^{-3}$"],
             [("tab:blue","-"),("tab:cyan","--"),("tab:red","-"),("tab:orange","--")],A/"CNN.pdf")
    learning([T/k for k in ["resnet18_scratch_20","resnet18_scratch_lr1e-3_20","resnet18_imagenet_20"]],
             [r"ResNet18, $\eta_0=0.0002$",r"ResNet18, $\eta_0=0.001$",r"ImageNet, $\eta_0=0.0002$"],
             [(c,"-") for c in colors],A/"ResNet.pdf")
    stats=readcsv(P/"test_results/metrics.csv")
    points=readcsv(P/"test_results/roc_points.csv")
    fig,ax=plt.subplots(figsize=(7.1,4.35))
    ax.plot([0,1],[0,1],"k--",alpha=.7,lw=1)
    for rec,label,c in zip(stats,["CNN","ResNet18","ResNet18 z ImageNet"],colors):
        x,y=np.array([(float(q["fpr"]),float(q["tpr"])) for q in points if q["model"]==rec["model"]]).T
        ax.plot(x,y,color=c,lw=1.8,label=f"{label} (AUC = {float(rec['test_auc']):.4f})")
        ax.scatter(1-float(rec["specificity"]),float(rec["sensitivity"]),color=c,zorder=3,s=50,edgecolor="white")
    ax.set(xlabel="Delež lažno pozitivnih napovedi",ylabel="Delež pravilno pozitivnih napovedi",xlim=(-.008,1.008),ylim=(-.01,1.02))
    ax.legend(loc="lower right",fontsize=10)
    save(fig,A/"ROC.pdf")
    data=readcsv(P/"interpretation/noise.csv")
    s=np.unique([float(r['sigma']) for r in data])
    fig,axes=plt.subplots(2,2,figsize=(10,6.1),layout='constrained',sharex=True)
    for ax,keys,label in zip(axes.flat,[["auc"],["accuracy"],["sensitivity","specificity"],["changed"]],
                               ["AUC","Točnost","Delež","Št. sprememb razreda"]):
        for c,key in zip(colors,keys):
            v=[np.array([float(r[key]) for r in data if float(r["sigma"])==t]) for t in s]
            ax.plot(s,[u.mean() for u in v],'.-',ms=8,color=c,label="Občutljivost" if key=='sensitivity' else "Specifičnost")
            ax.fill_between(s,[u.min() for u in v],[u.max() for u in v],color=c,alpha=.22)
        ax.set(ylabel=label,xticks=[0,.01,.02,.04,.06,.08,.1])
    axes[1,0].legend(fontsize=9,loc="best")
    for ax in axes[1]: ax.set_xlabel(r"$\sigma$")
    save(fig,A/"sum.pdf")
    for name in ['responses','filters']:
        shutil.copyfile(P/f'interpretation/{name}.png',A/f'{name}.png')
    shutil.copyfile(P/'test_results/confusion.png',A/'matrike.png')

def local():
    sys.path.insert(0,str(P))
    import torch
    from helpers.model import ModelCT
    torch.set_num_threads(5)
    for subdir,name in [('saliency','FN'),('saliency','FP'),('activations','stages'),('activations','channels')]:
        shutil.copyfile(P/f'local_runs/{subdir}/{name}.png',L/f'{name}.png')
    train=json.loads((D/'train_info.json').read_text())
    fig,axs=plt.subplots(2,3,figsize=(8,5.25),gridspec_kw={'wspace':.03,'hspace':.03})
    for i in [0,1]:
        files=[f for f,y in train if y==i][:3]
        for ax,file in zip(axs[i],files):
            ax.imshow(np.rot90(np.load(D/file)[0]),cmap='gray',vmin=0,vmax=1)
            ax.axis("off")
    save(fig,L/"primeri.png")
    test=json.loads((D/'test_info.json').read_text())
    x=np.stack([np.load(D/f) for f,y in test[:10]])
    record=json.loads((P/'test_results/selection.json').read_text())['ResNet18 z utežmi ImageNet']
    model=ModelCT(weights=None)
    model.load_state_dict(torch.load(T/record["weights"], map_location="cpu",weights_only=True))
    model.eval()
    inp=torch.tensor(x,requires_grad=True)
    pred=model(inp).sigmoid().flatten()
    g=torch.autograd.grad(pred.mean(),inp)[0].abs().sum(dim=(1,2,3)).numpy()
    g=g/g.sum()
    pred=pred.detach().numpy()
    assert test[0][1]==0 and np.isclose(pred.mean(),.7774083,atol=.00002)
    print("P",pred,"mean",pred.mean(),"gradient",g)
    fig,ax=plt.subplots(figsize=(8,2.7))
    n=np.arange(1,11)
    ax.bar(n-.18,pred,width=.36,label=r"$p_i$")
    ax.bar(n+.18,g,width=.36,label=r"$G_i/\sum_j G_j$")
    ax.axhline(pred.mean(),color='black',ls='--',label=r"$\bar p$")
    ax.set(xticks=n,xlabel='Zaporedna številka rezine',ylim=(0,1.04),xlim=(.35,12.7))
    ax.legend(loc='upper right',fontsize=10)
    save(fig,L/"rezine.pdf")
    from helpers.noise import add_noise
    fig,axs=plt.subplots(1,4,figsize=(10,2.75),gridspec_kw={'wspace':.025})
    for ax,s in zip(axs,[0,.01,.05,.1]):
        a=add_noise(x,s,np.random.default_rng(42))
        ax.imshow(np.rot90(a[4,0]),vmin=0,vmax=1,cmap="gray",interpolation="nearest")
        ax.axis("off")
        ax.set_title(r"$\sigma = %g$"%s)
    save(fig,L/"sum_primer.png")

if __name__=="__main__":
    aggregate()
    if D.is_dir(): local()
