"""Create aggregate public-data evidence; no waveforms, predictions or weights copied."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from arc.dataset import write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root,out=Path(args.run_root),Path(args.output)
    if out.exists(): raise FileExistsError('choose a new summary directory')
    runs={}
    for name,folder in [('Handcrafted RF','baseline-full'),('Frozen TinyMyo + RF','tinymyo-full')]:
        directory=root/folder
        runs[name]={part:json.loads((directory/f'{part}.json').read_text()) for part in ['validation','test']}
        for filename,key in [('latency-compiled.json','latency'),('events-reviewed.json','events')]:
            path = directory/filename
            if key == 'latency' and not path.exists():
                path = directory/'latency.json'
            if path.exists():
                data=json.loads(path.read_text())
                runs[name][key]={k:v for k,v in data.items() if k not in ('sessions','sample_session')}
    splits=json.loads((root/'splits.json').read_text())
    summary={'scope':'public UCL swallowing/confound comparison, not palate-press recognition',
             'split_participant_counts':{k:len(v) for k,v in splits.items()},
             'validation_selection_metric':'macro F1 counting confidence abstention as missed',
             'comparison':runs,
             'limitations':['two held-out participants only; one control and one throat-cancer participant',
                            'source_null is not confirmed rest; no palate-press class',
                            'homogeneous-window classification coverage is conditional; see exclusions',
                            'raw source lacks independent lead-off/contact/clipping flags',
                            'no hardware, pressure correctness, phone or apnea validation',
                            'TinyMyo weights unchanged and not redistributed; downstream rights unresolved']}
    write_json(out/'summary.json',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'figure.facecolor':'#111213','axes.facecolor':'#111213','text.color':'#eeeeee',
                         'axes.labelcolor':'#eeeeee','xtick.color':'#cccccc','ytick.color':'#cccccc','font.size':9})
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    short=['Source null','Preparation','Swallow','Cough','Speech']
    for axis,(name,reports) in zip(axes,runs.items()):
        report=reports['test']
        matrix=np.array(report['confusion_matrix'],dtype=float)[1:]
        pct=np.divide(matrix,matrix.sum(axis=1,keepdims=True),out=np.zeros_like(matrix),where=matrix.sum(axis=1,keepdims=True)>0)*100
        axis.imshow(pct,cmap='Greys_r',vmin=0,vmax=100,aspect='auto')
        for i in range(5):
            for j in range(6): axis.text(j,i,f'{pct[i,j]:.0f}%',ha='center',va='center',color='black' if pct[i,j]>55 else 'white')
        axis.set_xticks(range(6),['Abstain',*short],rotation=35,ha='right')
        axis.set_yticks(range(5),short)
        axis.set_title(f"{name}\nMacro F1 {report['macro_f1_counting_abstention_missed']:.3f}",color='white',pad=14)
        axis.set_xlabel('Prediction');axis.set_ylabel('Source label')
    fig.suptitle('UCL participant-held-out results | rows normalized | no palate-press class',color='white',fontsize=13)
    fig.savefig(out/'confusion.png',dpi=180)
    plt.close(fig)
    print(json.dumps({'output':str(out.resolve()),'models':list(runs),'real_public_data':True,'demo_ready':False}))


if __name__=='__main__': main()
