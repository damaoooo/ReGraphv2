"""Original Asm2vec author train/inference, gated on exact complete feature sets."""
import csv
import json
from pathlib import Path
import os
import time
from rell.finalize_original import docker,wait_exit
from rell.continue_original import ROOT,digest


def wait_file(path,failure_exit=None):
    while not Path(path).exists():
        if failure_exit and Path(failure_exit).exists() and Path(failure_exit).read_text().strip()!='0':
            raise RuntimeError('Prerequisite failed: '+failure_exit)
        time.sleep(60)


def verify_walk_coverage(directory,selection):
    mapping=json.loads((directory/'id2func.json').read_text())
    selected=json.loads(selection.read_text())
    expected={path+':'+hex(a) for path,addresses in selected.items() for a in addresses}
    if set(mapping.values())!=expected:raise ValueError('Asm2vec preprocessing changed function coverage')
    seen=set();csv.field_size_limit(1024**3)
    with (directory/'random_walks_a2v.csv').open() as f:
        for row in csv.DictReader(f):
            if row['random_walk'].strip():seen.add(row['func_id'])
    if seen!=set(mapping):raise ValueError('Empty/missing Asm2vec random walks')


def main():
    raise RuntimeError("Superseded by approved v1.2: archive-derived selections/features prohibited. Use rell.fresh_pipeline.")
    os.chdir(ROOT)
    if json.loads(Path('reports/PROTOCOL_AUDIT.json').read_text())['status']!='passed':raise ValueError('Protocol gate failed')
    smokes=json.loads(Path('reports/ASM_REAL_INPUT_GATES.json').read_text())
    if {r['variant'] for r in smokes}!={'original','Oc','O3'}:raise ValueError('Missing Asm2vec real-input gates')
    raw='runs/original/features/training/complete.json'
    wait_file(raw,'artifacts/logs/original_continuation.exit')
    root=ROOT/'runs/original';walks=root/'asm_walks_training'
    docker('rell-asm2vec:cpu',['python','/repo/Models/Asm2vec/i2v_preprocessing_serial.py',
        '-i','/repo/runs/original/features/training/acfg_disasm_Dataset-1_training',
        '-o','/repo/runs/original/asm_walks_training'],'artifacts/logs/asm_original_preprocessing_train.log',4,'48g')
    verify_walk_coverage(walks,root/'protocol/features/training/selected_training_Dataset-1.json')
    trained=root/'asm2vec';marker=trained/'training_complete.json'
    proof={'feature_complete_sha256':digest(raw),'walks_sha256':digest(walks/'complete.json'),
           'protocol_audit_sha256':digest('reports/PROTOCOL_AUDIT.json'),'epochs':10,'workers':4}
    if marker.exists():
        prior=json.loads(marker.read_text())
        if prior['proof']!=proof or prior['checkpoint_sha256']!=digest(trained/'asm2vec_checkpoint'):raise ValueError('Training provenance mismatch')
    else:
        if trained.exists() and any(trained.iterdir()):raise ValueError('Incomplete Asm2vec run preserved; unsafe epoch resume prohibited')
        docker('rell-asm2vec:cpu',['python','/repo/Models/Asm2vec/i2v.py','--asm2vec','--train','-e','10','-w','4',
            '--inputdir','/repo/runs/original/asm_walks_training','-o','/repo/runs/original/asm2vec'],
            'artifacts/logs/asm_original_train.log',4,'48g')
        marker.write_text(json.dumps({'proof':proof,'checkpoint_sha256':digest(trained/'asm2vec_checkpoint')},indent=2)+'\n')
    wait_file('runs/original/features/testing/complete.json','artifacts/logs/original_evaluation_queue.exit')
    docker('rell-asm2vec:cpu',['python','/repo/Models/Asm2vec/i2v_preprocessing_serial.py',
        '-i','/repo/runs/original/features/testing/acfg_disasm_Dataset-1_testing','-o','/repo/runs/original/asm_walks_testing',
        '-v','/repo/runs/original/asm_walks_training/vocabulary.csv'],
        'artifacts/logs/asm_original_preprocessing_test.log',4,'48g')
    verify_walk_coverage(root/'asm_walks_testing',root/'protocol/features/testing/selected_testing_Dataset-1.json')
    docker('rell-asm2vec:cpu',['python','/repo/Models/Asm2vec/i2v.py','--asm2vec','--inference','-e','10','-w','4',
        '--inputdir','/repo/runs/original/asm_walks_testing','-c','/repo/runs/original/asm2vec',
        '-o','/repo/runs/original/asm2vec_inference'],'artifacts/logs/asm_original_inference.log',4,'48g')
    from rell.score import score_dataset
    destination=root/'asm2vec_metrics'
    score_dataset(root/'protocol',[root/'asm2vec_inference/embeddings.csv'],'asm2vec','custom Asm2vec10/10epochs',destination)
    (destination/'formal_gate.json').write_text(json.dumps({'formal_ready':True,'training_proof':proof,
        'test_coverage_sha256':digest(root/'features/testing/complete.json')},indent=2)+'\n')
    from rell.results import collect
    collect()


if __name__=='__main__':main()
