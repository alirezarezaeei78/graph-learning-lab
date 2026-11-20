"""Original figures from executed aggregate results, with editable SVGs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).parent/'experiments/2026-11-20'
COLORS=['#146b91','#b45024']
POLICIES=['frozen_clean_degree','recomputed_receiver_degree']
NAMES=['Clean symmetric','Cited → citing','Citing → cited','Random arcs (3 draws)','Self loops only']
CONDITIONS=['clean_symmetric','cited_to_citing','citing_to_cited','random_count_control','self_loops_only']


def export(fig,name):
    fig.savefig(ROOT/(name+'.png'),dpi=100,facecolor=fig.get_facecolor())
    svg=ROOT/(name+'.svg')
    fig.savefig(svg,format='svg',metadata={'Date':None})
    svg.write_text('\n'.join(x.rstrip() for x in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8',newline='\n')
    plt.close(fig)


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'axes.spines.top':False,
        'axes.spines.right':False,'svg.fonttype':'none','svg.hashsalt':'direction-20261120'})
    summary=json.loads((ROOT/'summary.json').read_text(encoding='utf-8'))
    results=json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
    def row(policy,condition,degree='all',model='GCN'):
        rows=summary['summary_rows'] if degree=='all' else summary['degree_rows']
        return next(x for x in rows if x['normalization']==policy and x['condition']==condition and x['degree_bin']==degree and x['model']==model)
    fig=plt.figure(figsize=(12.8,6.7),dpi=100,facecolor='#f5f4ee')
    a=fig.add_axes([0,0,1,1]);a.set(xlim=(0,1280),ylim=(670,0));a.axis('off')
    def text(x,y,t,size=20,color='#163241',weight='normal',**kw):a.text(x,y,t,fontsize=size,color=color,va='top',weight=weight,**kw)
    def box(x,y,w,h,color):a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=12',facecolor=color,edgecolor='none'))
    text(48,32,'Same graph. Different message direction.',29,weight='bold')
    text(48,88,'Executed local study • 30,000-node citation subgraph • six frozen GCN / MLP models',17)
    for x,title,n,detail in [(48,'TRAIN',10072,'through 2017'),(450,'VALIDATION',7059,'2018'),(852,'TEST',12869,'2019 onward')]:
        box(x,139,380,120,'#dce7e7');text(x+20,153,title,15,color='#146b91',weight='bold');text(x+20,184,f'{n:,} nodes',25,weight='bold');text(x+20,226,detail,14)
    text(48,269,'A matrix row receives from its column.  If u cites v:',21,weight='bold')
    text(48,309,'A[u,v] = 1   ⇒   v sends to u',23,color=COLORS[0],weight='bold')
    text(676,309,'A[v,u] = 1   ⇒   u sends to v',23,color=COLORS[1],weight='bold')
    for x,title,count in [(48,'Clean symmetric',768838),(350,'Cited → citing',385857),(652,'Citing → cited',385857),(954,'Random control',385857)]:
        box(x,374,278,103,'#ffffff');text(x+14,389,title,18,weight='bold');text(x+14,424,f'{count:,} arcs',23,weight='bold')
    text(48,505,'Primary: clean degrees frozen.  Secondary: receiver degrees recomputed.',21,weight='bold')
    text(48,546,'Exactly one self-loop per node; same features, masks and model weights.\nActual citation arcs; matched-count random draws use seeds 101 / 202 / 303.',18,linespacing=1.5)
    text(48,623,'OGB ogbn-arxiv v1 • ODC-BY • modified, exposed transductive task; not a full benchmark score.',14,color='#485a66')
    export(fig,'01-direction-and-task')

    fig,axes=plt.subplots(2,1,figsize=(10.8,14.8),dpi=100,facecolor='#f5f4ee')
    fig.subplots_adjust(left=.32,right=.94,bottom=.22,top=.77,hspace=.65)
    fig.text(.05,.975,'Direction and normalization\nboth change the result',fontsize=25,weight='bold',color='#163241',linespacing=1.2,va='top')
    fig.text(.05,.875,'Frozen GCN • same 12,869 test nodes • no refitting',fontsize=17,color='#485a66')
    for axis,metric,title,limit in zip(axes,['accuracy','macro_f1_40'],['Accuracy (%)','Macro-F1 over 40 classes (%)'],[100,40]):
        for pi,policy in enumerate(POLICIES):
            for ci,condition in enumerate(CONDITIONS):
                record=row(policy,condition)[metric];mean,lo,hi=[100*record[k] for k in ['mean','min','max']]
                y=ci+(-.23 if pi==0 else .23)
                axis.errorbar(mean,y,xerr=[[max(0,mean-lo)],[max(0,hi-mean)]],fmt='o' if pi==0 else '^',
                    color=COLORS[pi],capsize=4,markersize=8,elinewidth=2,
                    label=['Clean degree frozen','Degree recomputed'][pi] if ci==0 and metric=='accuracy' else None)
                axis.text(mean+1.5,y,f'{mean:.2f}',fontsize=16,va='center',color=COLORS[pi])
        reference=row(POLICIES[0],'clean_symmetric',model='MLP')[metric]['mean']*100
        axis.axvline(reference,color='#56656e',ls='--',lw=1.5)
        axis.set(xlim=(0,limit),ylim=(4.6,-.6),xlabel=title)
        axis.set_yticks(range(5));axis.set_yticklabels(NAMES,fontsize=17)
        axis.grid(axis='x',alpha=.2);axis.set_axisbelow(True)
    fig.legend(loc='upper left',bbox_to_anchor=(.31,.85),ncol=1,frameon=False,fontsize=16)
    mlp=row(POLICIES[0],'clean_symmetric',model='MLP')
    fig.text(.05,.145,f"Dashed MLP means: accuracy {100*mlp['accuracy']['mean']:.2f}% / macro-F1 {100*mlp['macro_f1_40']['mean']:.2f}%",fontsize=15,color='#56656e')
    fig.text(.05,.10,'Points: means. Bars: observed min–max, not confidence intervals.',fontsize=16,color='#163241')
    fig.text(.05,.052,'Three training seeds; random controls pool 3 graph draws × 3 model seeds.\nAll conditions, supports and outcomes are retained in CSV / JSON.',fontsize=14,color='#485a66',linespacing=1.5)
    export(fig,'02-measured-direction-results')

    bins=['0-2','3-10','11+'];selected=CONDITIONS[1:];labels=['Cited →\nciting','Citing →\ncited','Random\narcs','Self loops\nonly']
    arrays=[]
    for policy in POLICIES:
        arrays.append(np.array([[100*(row(policy,c,b)['accuracy']['mean']-row(policy,'clean_symmetric',b)['accuracy']['mean']) for c in selected] for b in bins]))
    maximum=max(float(np.abs(x).max()) for x in arrays)
    fig,axes=plt.subplots(2,1,figsize=(10.8,12.4),dpi=100,facecolor='#f5f4ee')
    fig.subplots_adjust(left=.31,right=.91,bottom=.16,top=.83,hspace=.65)
    fig.text(.04,.96,'Failures differ across fixed degree groups',fontsize=24,weight='bold',color='#163241')
    fig.text(.04,.905,'Mean test accuracy change from clean GCN (percentage points)',fontsize=16,color='#485a66')
    for axis,policy,values in zip(axes,POLICIES,arrays):
        image=axis.imshow(values,cmap='RdBu',vmin=-maximum,vmax=maximum,aspect='auto')
        axis.set_xticks(range(4));axis.set_xticklabels(labels,fontsize=16)
        names=[]
        for i,b in enumerate(bins):
            clean=row(policy,'clean_symmetric',b)
            names.append(f"Degree {b} • n={clean['n']:,}\nClean accuracy {100*clean['accuracy']['mean']:.2f}%")
            for k in range(4):axis.text(k,i,f'{values[i,k]:+.2f}',ha='center',va='center',fontsize=25,weight='bold',color='white' if abs(values[i,k])>.52*maximum else '#172d3c')
        axis.set_yticks(range(3));axis.set_yticklabels(names,fontsize=16)
        axis.set_title('Clean degrees frozen' if policy==POLICIES[0] else 'Receiver degrees recomputed',loc='left',fontsize=19,pad=15,weight='bold')
        for spine in axis.spines.values():spine.set_visible(False)
    cb=fig.colorbar(image,ax=axes.ravel().tolist(),fraction=.035,pad=.035);cb.set_label('Accuracy change (pp)',fontsize=15)
    fig.text(.04,.075,'Groups use original undirected degree and never change with removal.',fontsize=17,color='#163241')
    fig.text(.04,.035,'Means across 3 model seeds; random arcs also use 3 fixed draws. Descriptive subgroup evidence.\nKnown capped task, not independent validation or a causal explanation of errors.',fontsize=14,color='#485a66',linespacing=1.4)
    export(fig,'03-degree-failure-analysis')


if __name__=='__main__':main()
