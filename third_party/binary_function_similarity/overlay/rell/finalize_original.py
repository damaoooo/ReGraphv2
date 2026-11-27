"""Complete original-input scoring after all strict feature gates pass.

Uses independent CPU containers and original budgets. Refuses missing features
and never scores the inconsistent released pair tables. Logs every command.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from rell.continue_original import ROOT, run, digest


def wait_exit(path):
    path=Path(path)
    while not path.exists():time.sleep(60)
    if path.read_text().strip()!='0':raise RuntimeError('Prerequisite failed: '+str(path))


def docker(image,command,log,cpus=4,memory='32g'):
    run(['docker','run','--rm','--cpus='+str(cpus),'--memory='+memory,'--network=none',
         '-e','CUDA_VISIBLE_DEVICES=-1','-e','NVIDIA_VISIBLE_DEVICES=void',
         '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
         '-e','TF_NUM_INTRAOP_THREADS='+str(cpus),'-e','TF_NUM_INTEROP_THREADS=1',
         '-v',str(ROOT)+':/repo:ro','-v',str(ROOT/'runs/original')+':/repo/runs/original',
         image]+command,log)


def fuzzy(method):
    prefix='acfg_disasm' if method=='catalog1' else 'fss'
    output=ROOT/'runs/original'/('formal_'+method+'_features');output.mkdir(exist_ok=True)
    # fss_simhasher and catalog1 are in their respective image /code directories.
    docker('rell-'+method+':cpu',['bash','-c','export PYTHONPATH=/code; exec python /repo/rell/fuzzy.py '+
        '--method '+method+' --input /repo/runs/original/features/testing/'+prefix+'_Dataset-1_testing '+
        '--output /repo/runs/original/formal_'+method+'_features --workers 2'],
        'artifacts/logs/formal_original_'+method+'_features.log',2,'8g')
    from rell.score import score_dataset
    destination=Path('runs/original')/(method+'_metrics')
    if not destination.exists():
        score_dataset('runs/original/protocol',[output/'features.csv'],method,
                      'signature128' if method=='catalog1' else 'G+M(0,1,1)',destination)
    (destination/'formal_gate.json').write_text(json.dumps({'formal_ready':True,
        'protocol_audit_sha256':digest('reports/PROTOCOL_AUDIT.json'),
        'feature_coverage_sha256':digest('runs/original/features/testing/complete.json'),
        'inference_summary_sha256':digest(output/'summary.json')},indent=2)+'\n')


def neural(model,image):
    wait_exit('artifacts/logs/rell-original-'+model+'-train.exit')
    gate=json.loads(Path('runs/original/neural_train_gate.json').read_text())
    # Training uses /output; preserve that exact checkpoint/config mount on test.
    modelout=ROOT/'runs/original'/model
    run(['docker','run','--rm','--cpus=4','--memory=32g','--network=none',
         '-e','CUDA_VISIBLE_DEVICES=-1','-e','NVIDIA_VISIBLE_DEVICES=void',
         '-e','TF_NUM_INTRAOP_THREADS=4','-e','TF_NUM_INTEROP_THREADS=1',
         '-v',str(ROOT)+':/repo:ro','-v',str(modelout)+':/output',image,
         'python','/repo/rell/model_run.py','--model',model,'--mode','test',
         '--dataset-root','/repo/runs/original/protocol','--features-root','/repo/runs/original/preprocessing',
         '--output','/output','--input-fingerprint',gate['input_fingerprint'],
         '--gate-report','/repo/runs/original/neural_train_gate.json'],
         'artifacts/logs/formal_original_'+model+'_inference.log')
    import pandas as pd
    from rell.evaluation import attach_scores,ranking_metrics,auc_metrics
    rows=[]
    for rank,metric in [(False,auc_metrics),(True,ranking_metrics)]:
        scored={}
        for sign in ['pos','neg']:
            source=sign+('_rank' if rank else '')+'_testing_Dataset-1.csv'
            prediction=source.replace('.csv','_sim.csv')
            if sign=='pos' and not rank:prediction='pos_testing_Dataset-_sim2.csv' # upstream filename
            scored[sign]=attach_scores(pd.read_csv(Path('runs/original/protocol/pairs/testing')/source),pd.read_csv(modelout/prediction))
        result=metric(scored['pos'],scored['neg']);result['metric_family']='ranking' if rank else 'similarity';rows.append(result)
    dest=Path('runs/original')/(model+'_metrics');dest.mkdir(exist_ok=True)
    pd.concat(rows,ignore_index=True).to_csv(dest/'metrics.csv',index=False)
    (dest/'formal_gate.json').write_text(json.dumps({'formal_ready':True,'training_gate':gate,
        'test_feature_coverage_sha256':digest('runs/original/features/testing/complete.json')},indent=2)+'\n')


def main():
    raise RuntimeError("Superseded by approved v1.2: archive-derived selections/features prohibited. Use rell.fresh_pipeline.")
    os.chdir(ROOT)
    wait_exit('artifacts/logs/ida_original_testing.exit')
    run([sys.executable,'-m','rell.merge_features','--protocol','runs/original/protocol',
        '--archive','data/author/extracted','--fills','data/ida/original_testing',
        '--output','runs/original/features/testing','--split','testing','--kinds','disasm','numerical','fss'],
        'artifacts/logs/merge_original_testing.log')
    errors={}
    # Fuzzy methods remain independent of neural training failures.
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks={m:pool.submit(fuzzy,m) for m in ['catalog1','fss']}
        for method,future in tasks.items():
            try:future.result()
            except Exception as exc:errors[method]=repr(exc)
    try:
        wait_exit('artifacts/logs/original_continuation.exit')
        docker('rell-gmn:cpu',['python','/repo/rell/prepare_neural.py','--features','/repo/runs/original/features',
            '--output','/repo/runs/original/preprocessing','--splits','testing'],'artifacts/logs/prepare_original_testing.log')
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks={m:pool.submit(neural,m,image) for m,image in [('gmn','rell-gmn:cpu'),('s2v-opc','rell-s2v:cpu')]}
            for method,future in tasks.items():
                try:future.result()
                except Exception as exc:errors[method]=repr(exc)
    except Exception as exc:errors['neural_preparation']=repr(exc)
    Path('runs/original/evaluation_status.json').write_text(json.dumps({'errors':errors,'finished_at':time.time()},indent=2)+'\n')
    from rell.results import collect
    collect()
    if errors:raise RuntimeError(errors)


if __name__=='__main__':main()
