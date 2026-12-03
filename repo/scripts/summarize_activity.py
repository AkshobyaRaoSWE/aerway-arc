"""Create aggregate public-data evidence; no waveforms, predictions or weights copied."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from arc.dataset import write_json
from arc.activity import CLASSES


# Publication is opt-in per field; future diagnostics must stay private by default.
AGGREGATE_FIELDS = set("""windows coverage accuracy_counting_abstention_wrong argmax_accuracy
selective_accuracy macro_f1_counting_abstention_missed confidence_threshold ungated_macro_f1 test_status confusion_labels confusion_matrix
multiclass_brier total_windows eligible_windows eligible_fraction coverage_scope
coverage_among_eligible_windows accepted_fraction_all_windows partition exclusions synthetic_only
model_digest classifier_seconds classifier_ms_per_window limitations tp fp fn reference_events
predicted_events censored_reference_events excluded_predictions scored_decision_seconds precision
recall f1 mean_participant_f1 false_positives_per_minute threshold rule timeline_digest
empty_event_f1_convention clinical_validation palate_press_supported candidate
mean_absolute_recording_count_error matched_onset_mae_s matched_offset_mae_s scope
iou_threshold min_event_duration_s gap_merge_s platform model_initialization_ms repeats median_ms
p95_ms window_ms hop_ms window_duration_ms device torch_threads packages excludes""".split())


def aggregate_report(report):
    result = {key: value for key, value in report.items()
              if key in AGGREGATE_FIELDS and not isinstance(value, dict)}
    for field, allowed in (
            ('exclusions', {'missing_or_invalid_samples', 'clipped', 'flatline', 'invalid_annotation', 'mixed_label_window'}),
            ('packages', {'torch', 'timm', 'safetensors', 'einops'})):
        if field in report:
            result[field] = {key: value for key, value in report[field].items()
                             if key in allowed and type(value) in (int, float, str)}
    if 'per_class' in report:
        result['per_class'] = {
            label: {key: value for key, value in values.items()
                    if key in ('precision', 'recall', 'f1', 'support')}
            for label, values in report['per_class'].items() if label in CLASSES}
    return result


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
        runs[name]={part:aggregate_report(json.loads((directory/f'{part}.json').read_text())) for part in ['validation','test']}
        for filename,key in [('latency-compiled.json','latency'),('events-reviewed.json','events')]:
            path = directory/filename
            if key == 'latency' and not path.exists():
                path = directory/'latency.json'
            if path.exists():
                data=json.loads(path.read_text())
                runs[name][key]=aggregate_report(data)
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
