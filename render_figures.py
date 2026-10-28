"""Original technical figures drawn only from the saved aggregate experiment."""
from pathlib import Path
import json
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent / 'experiments/2026-10-28'
NAVY, TEAL, AMBER = '#183047', '#087f86', '#d68e2e'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13,
                     'text.color': NAVY, 'axes.labelcolor': NAVY,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'svg.fonttype': 'none'})


def save(fig, name):
    fig.savefig(BASE / (name + '.png'), dpi=160, facecolor='white')
    fig.savefig(BASE / (name + '.svg'), facecolor='white')
    path = BASE / (name + '.svg')
    path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines()) + '\n', encoding='utf-8')
    plt.close(fig)


def render():
    baseline = json.loads((BASE/'baseline-results.json').read_text())
    frame = pd.read_csv(BASE/'aggregate-stress.csv')
    selected = frame[(frame.split == 'test') & (frame.original_degree_bin == 'all')]
    fig, ax = plt.subplots(figsize=(10, 6.25))
    ax.set(xlim=(0, 10), ylim=(0, 6.25))
    ax.axis('off')
    fig.subplots_adjust(left=.025, right=.975, bottom=.03, top=.96)
    ax.text(.3, 5.92, 'A controlled missing-edge test', fontsize=23, weight='bold')
    ax.text(.3, 5.51, '30,000-node capped ogbn-arxiv task · transductive visibility', fontsize=14)
    boxes = [(.3,3.86,2.8,1.25,'Freeze the task',
              'Real citations + 128 features\nTrain 10,072 · Valid 7,059\nTest 12,869 · 40 classes'),
             (3.6,3.86,2.8,1.25,'Fit clean models',
              'MLP and GCN: 128 → 64 → 40\n3 seeds · same initial layers\nValidation selects checkpoints'),
             (6.9,3.86,2.8,1.25,'Reload and freeze',
              'Replay saved model logits\nNo fitting on corrupted graphs\nNo test-driven model choice'),
             (.3,1.76,4.25,1.35,'Corrupt the graph at inference',
              'Keep 100%, 75%, 50%, 25%, 0%\n3 nested random masks · same node IDs\nSelf-loops retained; normalization recomputed'),
             (5.15,1.76,4.55,1.35,'Score fixed evaluation nodes',
              'GCN changes with its input graph; MLP stays fixed\nAccuracy + macro-F1 over 40 classes\nError slices use ORIGINAL graph degree')]
    for x,y,w,h,title,body in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08',
                                   facecolor='#edf5f6', edgecolor='#d5e1e8'))
        ax.text(x+.12,y+h-.28,title,fontsize=13,weight='bold')
        ax.text(x+.12,y+h-.56,body,fontsize=11.3,va='top',linespacing=1.55)
    for x1,y1,x2,y2 in [(3.15,4.49,3.48,4.49),(6.45,4.49,6.78,4.49),
                           (8.25,3.73,2.45,3.26),(4.68,2.45,5.01,2.45)]:
        ax.annotate('',xy=(x2,y2),xytext=(x1,y1),
                    arrowprops={'arrowstyle':'->','color':TEAL,'lw':2})
    ax.text(.3,.95, '384,419 original undirected citation pairs · 10,856 parameters per model',fontsize=13,weight='bold')
    ax.text(.3,.5, 'Schematic workflow. Later-node features/edges are visible; only training labels enter fitting.\nModified sampled task, not a full OGB benchmark or historical deployment simulation.', fontsize=11.7)
    save(fig,'workflow')

    fig, axes = plt.subplots(1,2,figsize=(10,6.25))
    fig.subplots_adjust(left=.09,right=.97,bottom=.32,top=.76,wspace=.28)
    fig.suptitle('How the frozen models respond to missing edges',x=.055,y=.96,ha='left',fontsize=21,weight='bold')
    fig.text(.055,.87,'Same 12,869 test nodes · 3 training seeds × 3 edge masks',fontsize=13)
    for ax, metric, label in zip(axes,['accuracy','macro_f1_40'],['Test accuracy (%)','Macro-F1, fixed 40 classes (%)']):
        for model,color,style in [('GCN',TEAL,'-'),('MLP',AMBER,'--')]:
            grouped=selected[selected.model==model].groupby('keep_fraction')[metric].agg(['mean','min','max'])
            x=grouped.index.to_numpy()*100
            ax.plot(x,grouped['mean']*100,style,marker='o',color=color,label=model,lw=2.2)
            ax.fill_between(x,grouped['min']*100,grouped['max']*100,color=color,alpha=.13)
        ax.set(xlim=(-3,103),ylim=(0,100),xlabel='Target citation pairs retained (%)',ylabel=label,xticks=[0,25,50,75,100])
        ax.grid(alpha=.18)
        ax.legend(frameon=False,loc='upper left')
    fig.text(.055,.13,'Bands: observed minimum–maximum across seeds/masks, NOT confidence intervals.\nAt 0%, self-loops remain and GCN weights stay graph-trained; this is not a refitted MLP.',fontsize=11.4,linespacing=1.6)
    fig.text(.055,.045,'Local experiment · capped transductive ogbn-arxiv task · code and all measured levels retained',fontsize=10.7)
    save(fig,'edge-retention')

    fig, ax=plt.subplots(figsize=(10,6.25))
    ax.axis('off')
    fig.subplots_adjust(left=.035,right=.965,top=.96,bottom=.05)
    ax.text(.015,.96,'Which nodes lose accuracy?',transform=ax.transAxes,fontsize=23,weight='bold')
    ax.text(.015,.88,'Test error rate by ORIGINAL citation degree · lower is better',transform=ax.transAxes,fontsize=14)
    rowvalues=[]
    for degree in ['0-2','3-10','11+']:
        f=frame[(frame.split=='test') & (frame.original_degree_bin==degree)]
        supports=f.n.unique()
        assert len(supports)==1
        vals=[degree,f'{supports[0]:,}']
        for model, keep in [('MLP',1),('GCN',1),('GCN',.5),('GCN',0)]:
            error=(1-f[(f.model==model)&(f.keep_fraction==keep)].accuracy.mean())*100
            vals.append(f'{error:.2f}%')
        rowvalues.append(vals)
    table=ax.table(cellText=rowvalues,colLabels=['Original\ndegree','Test\nnodes','MLP\nfixed','GCN\n100% kept','GCN\n50% kept','GCN\n0% kept'],
                   cellLoc='center',bbox=[.015,.34,.97,.42],colWidths=[.14,.14,.17,.18,.18,.18])
    table.auto_set_font_size(False);table.set_fontsize(14)
    for (row,col), cell in table.get_celld().items():
        cell.set_edgecolor('white');cell.set_facecolor('#edf5f6' if row else NAVY)
        if row==0:cell.set_text_props(color='white',weight='bold',fontsize=12)
    ax.text(.015,.22,'Means across 3 training seeds; corrupted GCN also averages 3 mask draws.\nBins are fixed before corruption so the compared node cohorts cannot drift.',transform=ax.transAxes,fontsize=12,linespacing=1.6)
    ax.text(.015,.08,'Capped 30,000-node transductive task · descriptive local stress test\nNo causal, deployment-frequency or full-benchmark claim.',transform=ax.transAxes,fontsize=11.6,linespacing=1.6)
    save(fig,'degree-errors')


if __name__=='__main__': render()
