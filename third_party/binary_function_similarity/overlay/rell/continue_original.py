"""Wait for verified feature fills, then launch author-budget CPU training.

This coordinator never treats partial extraction as usable training data. It
starts GMN matching and opcode GNN-s2v independently; other method commands
remain documented. Failures are recorded and preserve all outputs.
"""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def run(command,log):
    if command[:2]==['docker','run']:
        # Recheck other tasks at actual launch time, including queued runs.
        limits=[x.split('=',1)[1] for x in command if x.startswith('--memory=')]
        gib=float(limits[0].rstrip('gG')) if limits else 32
        while True:
            available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
            if available>=(gib+48)*1024**3 and os.getloadavg()[0]<max(2,(os.cpu_count() or 2)-4):break
            print('Waiting for CPU/memory headroom before container launch',flush=True)
            time.sleep(60)
    print(shlex.join(command),flush=True)
    with Path(log).open('a') as f:subprocess.run(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    raise RuntimeError("Superseded by approved v1.2: archive-derived selections/features prohibited. Use rell.fresh_pipeline.")
    os.chdir(ROOT)
    audit=json.loads(Path('reports/PROTOCOL_AUDIT.json').read_text())
    if audit['status']!='passed' or audit['issues']:raise ValueError('Protocol gate failed')
    for relative,sha in audit['files'].items():
        if digest(Path('runs/original/protocol')/relative)!=sha:raise ValueError('Protocol changed after audit')
    smokes=json.loads(Path('reports/REAL_INPUT_MODEL_GATES.json').read_text())
    for model in ['gmn','s2v']:
        for variant in ['original','Oc','O3']:
            if not any(x['model']==model and x['input_variant']==variant and x['epoch_resume_all_variables_exact'] and x['actual_loader_train_validation_inference'] for x in smokes):
                raise ValueError('Missing real-input model smoke gate')
    for split in ['training','validation']:
        exitfile=Path('artifacts/logs/ida_original_'+split+'.exit')
        print('Waiting for '+str(exitfile),flush=True)
        while not exitfile.exists():time.sleep(60)
        if exitfile.read_text().strip()!='0':raise ValueError(split+' extraction failed; no formal training launched')
        run([sys.executable,'-m','rell.merge_features','--protocol','runs/original/protocol',
             '--archive','data/author/extracted','--fills','data/ida/original_'+split,
             '--output','runs/original/features/'+split,'--split',split],
             'artifacts/logs/merge_original_'+split+'.log')
    output=ROOT/'runs/original/preprocessing';output.mkdir(parents=True,exist_ok=True)
    docker=['docker','run','--rm','--cpus=4','--memory=32g','--network=none',
            '-e','CUDA_VISIBLE_DEVICES=-1','-e','NVIDIA_VISIBLE_DEVICES=void',
            '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
            '-e','TF_NUM_INTRAOP_THREADS=4','-e','TF_NUM_INTEROP_THREADS=1',
            '-v',str(ROOT)+':/repo:ro']
    run(docker+['-v',str(output)+':/repo/runs/original/preprocessing','rell-gmn:cpu',
        'python','/repo/rell/prepare_neural.py','--features','/repo/runs/original/features',
        '--output','/repo/runs/original/preprocessing'], 'artifacts/logs/prepare_original_neural.log')
    proof={'protocol_audit_sha256':digest('reports/PROTOCOL_AUDIT.json'),
           'real_input_smoke_sha256':digest('reports/REAL_INPUT_MODEL_GATES.json'),
           'preprocessing':{split:digest(output/('Dataset-1_'+split)/'opcode_complete.json') for split in ['training','validation']}}
    fingerprint=hashlib.sha256(json.dumps(proof,sort_keys=True).encode()).hexdigest()
    gate=ROOT/'runs/original/neural_train_gate.json'
    gate.write_text(json.dumps({'formal_ready':True,'scope':'original GMN matching and opcode GNN-s2v training',
        'test_feature_coverage':'must pass independently before evaluation','input_fingerprint':fingerprint,'proof':proof},indent=2)+'\n')
    for model,image in [('gmn','rell-gmn:cpu'),('s2v-opc','rell-s2v:cpu')]:
        session='rell-original-'+model+'-train';modelout=ROOT/'runs/original'/model
        modelout.mkdir(parents=True,exist_ok=True)
        if subprocess.run(['tmux','has-session','-t',session],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
            print('Already running '+session,flush=True);continue
        command=docker+['--name',session,'-v',str(modelout)+':/output',image,'python','/repo/rell/model_run.py',
            '--model',model,'--mode','train','--dataset-root','/repo/runs/original/protocol',
            '--features-root','/repo/runs/original/preprocessing','--output','/output',
            '--input-fingerprint',fingerprint,'--gate-report','/repo/runs/original/neural_train_gate.json']
        if list((modelout/'checkpoints').glob('*.training-state.pkl')):command.append('--restore')
        log='artifacts/logs/'+session+'.log';exitfile='artifacts/logs/'+session+'.exit'
        body='cd '+shlex.quote(str(ROOT))+'\n'+shlex.join(command)+' > '+shlex.quote(log)+' 2>&1\nresult=$?\necho "$result" > '+shlex.quote(exitfile)+'\n'
        script=ROOT/'artifacts'/('run_'+session+'.sh');script.write_text('#!/usr/bin/env bash\n'+body)
        subprocess.run(['tmux','new-session','-d','-s',session,'bash '+shlex.quote(str(script))],check=True)
        print('Launched '+session,flush=True)
    Path('runs/original/neural_training_launched.json').write_text(json.dumps({'fingerprint':fingerprint,'proof':proof},indent=2)+'\n')


if __name__=='__main__':
    try:main()
    except Exception as exc:
        failure=ROOT/'artifacts/logs/original_continuation_failure.json'
        failure.write_text(json.dumps({'error':repr(exc),'time':time.time()},indent=2)+'\n')
        raise
