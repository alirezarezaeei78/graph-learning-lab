"""Original static measured isolation figures, with editable SVG and plot data."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, BLUE, ORANGE, GRAY = '#13243a', '#176bba', '#bb5a19', '#526276'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK,
    'axes.labelcolor': INK, 'xtick.color': GRAY, 'ytick.color': INK,
    'svg.fonttype': 'none', 'font.size': 12, 'axes.spines.top': False,
    'axes.spines.right': False})


def render(report, output):
    report, output = Path(report), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    r = json.loads(report.read_text(encoding='utf-8'))
    assert r['status'] == 'completed' and r['independent_audit']['status'] == 'passed'
    d = pd.DataFrame(r['rows'])
    test = d[(d.split == 'test') & (d.original_degree_bin == 'all')]
    primary = test[test.normalization == 'recomputed_receiver_degree']
    all_nodes = primary[primary.group == 'all']
    high = primary[(primary.condition == 'high_degree') & (primary.group == 'collateral_isolated')]
    clean = all_nodes[(all_nodes.condition == 'clean') & (all_nodes.model == 'GCN')]
    cut = all_nodes[(all_nodes.condition == 'high_degree') & (all_nodes.model == 'GCN')]
    mlp = all_nodes[(all_nodes.condition == 'clean') & (all_nodes.model == 'MLP')].accuracy.mean()*100
    colors = [BLUE, ORANGE, '#5b6f88']
    fig = plt.figure(figsize=(6.75,9.25),dpi=160,facecolor='white')
    fig.text(.065,.957,'When 600 nodes lose their neighbors',fontsize=18,weight='bold')
    fig.text(.065,.923,'Frozen models · 30,000-node citation subgraph',fontsize=11.5,color=GRAY)
    for x, title, subtitle in [(.065,'Select 600','2% of all nodes'),(.365,'Cut incident edges','Keep original masks'),(.665,'Keep self-loops','Recompute degrees')]:
        fig.add_artist(FancyBboxPatch((x,.821),.27,.073,boxstyle='round,pad=.01',transform=fig.transFigure,facecolor='#eef4fa',edgecolor='none'))
        fig.text(x+.011,.866,title,fontsize=10.9,weight='bold')
        fig.text(x+.011,.838,subtitle,fontsize=9.6,color=GRAY)
    fig.text(.065,.778,'All 12,869 test nodes',fontsize=15,weight='bold')
    ax=fig.add_axes([.30,.54,.61,.21])
    labels=['Clean','Low degree','High degree','Random sets']
    values=[]
    for label,cond in zip(labels,['clean','low_degree','high_degree','random']):
        rows=all_nodes[(all_nodes.model=='GCN') & (all_nodes.condition.str.startswith(cond) if cond=='random' else all_nodes.condition==cond)]
        values.append(rows.accuracy.to_numpy()*100)
    for i,v in enumerate(values):
        y=3-i;avg=v.mean()
        ax.errorbar(avg,y,xerr=np.array([[avg-v.min()],[v.max()-avg]]),fmt='o',color=BLUE,markersize=7,capsize=4,lw=1.5)
        ax.text(78.7,y,f'{avg:.2f}%',va='center',ha='right',fontsize=12,weight='bold')
    ax.axvline(mlp,color=GRAY,ls='--',lw=1.4)
    ax.set_yticks([3,2,1,0],labels,fontsize=11.5)
    ax.set_xlim(58,80);ax.set_ylim(-.5,3.5);ax.set_xticks([60,65,70,75])
    ax.set_xlabel('Accuracy (%)',fontsize=10.5,labelpad=1)
    ax.grid(axis='x',alpha=.15)
    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
    fig.text(.065,.467,f'GCN: mean + min/max. Dashed MLP: {mlp:.2f}%.',fontsize=10.5,color=GRAY)
    fig.text(.065,.444,'3 fitted seeds; random = 3 sets × 3 weights. Ranges are not CIs.',fontsize=9.8,color=GRAY)
    fig.add_artist(FancyBboxPatch((.065,.353),.85,.077,boxstyle='round,pad=.012',transform=fig.transFigure,facecolor='#f4f6f9',edgecolor='none'))
    fig.text(.08,.406,'High-degree cut: mixed whole-test result',fontsize=11,weight='bold')
    fig.text(.08,.373,f"Accuracy {clean.accuracy.mean()*100:.2f} → {cut.accuracy.mean()*100:.2f}%   |   macro-F1 {clean.macro_f1_40.mean()*100:.2f} → {cut.macro_f1_40.mean()*100:.2f}%",fontsize=11)
    fig.text(.065,.31,'913 other nodes also became isolated',fontsize=15,weight='bold',color=ORANGE)
    fig.text(.065,.282,'419 are test nodes. Compare this same cohort:',fontsize=11.5)
    cohort=high[high.model=='GCN']
    means=[cohort.clean_accuracy_same_nodes.mean()*100,cohort.accuracy.mean()*100,high[high.model=='MLP'].accuracy.mean()*100]
    for x,label,value,color in zip([.065,.365,.665],['GCN before cut','GCN after cut','MLP unchanged'],means,colors):
        fig.text(x,.229,f'{value:.2f}%',fontsize=21,weight='bold',color=color)
        fig.text(x,.202,label,fontsize=10.3,color=GRAY)
    fig.text(.065,.156,'Equal selected-node counts do not mean equal edge budgets.',fontsize=10.3,weight='bold')
    fig.text(.065,.127,'High-degree set: 22 test nodes; do not confuse it with this cohort.',fontsize=9.5,color=GRAY)
    fig.text(.065,.086,'Exploratory frozen-weight stress on a repeatedly exposed capped task.',fontsize=9.5,color=GRAY)
    fig.text(.065,.061,'Transductive later edges/features visible; not full OGB or independent validation.',fontsize=8.9,color=GRAY)
    fig.text(.065,.036,'Data: OGB ogbn-arxiv / MAG / skip-gram features (ODC-BY). Original plot.',fontsize=8.7,color=GRAY)
    fig.savefig(output/'isolation-overview.png',dpi=160)
    fig.savefig(output/'isolation-overview.svg')
    plt.close(fig)
    conditions=['low_degree','high_degree','random_101','random_202','random_303']
    rowlabels=['Low degree','High degree','Random 101','Random 202','Random 303']
    bins=['0-2','3-10','11+']
    matrices=[]
    for policy in ['recomputed_receiver_degree','frozen_clean_degree']:
        a=d[(d.split=='test')&(d.group=='all')&(d.model=='GCN')&(d.normalization==policy)]
        matrices.append(np.array([[a[(a.condition==c)&(a.original_degree_bin==b)].accuracy_delta_pp.mean() for b in bins] for c in conditions]))
    limit=max(abs(x).max() for x in matrices)
    fig=plt.figure(figsize=(6.75,8.5),dpi=160,facecolor='white')
    fig.text(.065,.958,'Original degree reveals different losses',fontsize=17.5,weight='bold')
    fig.text(.065,.925,'GCN accuracy change vs clean, on the same test nodes',fontsize=11.5,color=GRAY)
    fig.text(.065,.885,'Fixed bins: 0–2 (n=514) · 3–10 (n=3,885) · 11+ (n=8,470)',fontsize=10.5)
    for matrix,y,title in zip(matrices,[.54,.19],['Recomputed degrees — primary','Frozen clean degrees — sensitivity']):
        ax=fig.add_axes([.265,y,.61,.265])
        im=ax.imshow(matrix,vmin=-limit,vmax=limit,cmap='RdBu',aspect='auto')
        ax.set_title(title,loc='left',fontsize=12.2,pad=13,weight='bold')
        ax.set_xticks(range(3),['0–2','3–10','11+'],fontsize=12)
        ax.set_yticks(range(5),rowlabels,fontsize=11)
        ax.tick_params(length=0,pad=7)
        for i in range(5):
            for j in range(3):
                ax.text(j,i,f'{matrix[i,j]:+.2f}',ha='center',va='center',fontsize=13,weight='bold',color='white' if abs(matrix[i,j])>limit*.58 else INK)
        for spine in ax.spines.values():spine.set_visible(False)
    cb=fig.colorbar(im,cax=fig.add_axes([.265,.125,.61,.018]),orientation='horizontal')
    cb.set_label('Percentage points; negative = lower accuracy',fontsize=10,labelpad=3)
    cb.ax.tick_params(labelsize=9)
    fig.text(.065,.046,'Mean across 3 fixed model seeds. Same original bins for every row.',fontsize=9.5,color=GRAY)
    fig.text(.065,.022,'600 nodes per cut; unequal removed edges. Exploratory, not independent validation.',fontsize=8.8,color=GRAY)
    fig.savefig(output/'isolation-degree-effects.png',dpi=160)
    fig.savefig(output/'isolation-degree-effects.svg')
    plt.close(fig)
    # Matplotlib path formatting leaves trailing spaces; normalize editable SVG text.
    for svg in output.glob('*.svg'):
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
    plot_data={'all_test_gcn_accuracy_percent':{k:v.tolist() for k,v in zip(labels,values)},
               'mlp_all_test_accuracy_percent':mlp,'high_degree_collateral_test_accuracy_percent':dict(zip(['gcn_clean','gcn_isolated','mlp'],means)),
               'degree_delta_pp':{'conditions':conditions,'original_degree_bins':bins,
                   'recomputed':matrices[0].tolist(),'frozen_clean':matrices[1].tolist()}}
    (output/'plot-data.json').write_text(json.dumps(plot_data,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();render(a.report,a.output)
