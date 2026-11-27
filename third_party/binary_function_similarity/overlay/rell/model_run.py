"""Run pinned author-budget neural models inside their dedicated CPU image.

Example: python /repo/rell/model_run.py --model gmn --mode train
  --dataset-root /input/Dataset-1 --features-root /preprocessing --output /output
  --input-fingerprint SHA256 --gate-report /input/gates.json
The gate report must explicitly grant formal_ready; --diagnostic marks all outputs
non-formal and is only for investigating a dataset whose gates have failed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['NVIDIA_VISIBLE_DEVICES']='void'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',choices=['gmn','s2v-opc','s2v-manual'],required=True)
    p.add_argument('--mode',choices=['train','test'],required=True)
    p.add_argument('--dataset-root',type=Path,required=True)
    p.add_argument('--features-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--input-fingerprint',required=True)
    p.add_argument('--gate-report',type=Path)
    p.add_argument('--diagnostic',action='store_true')
    p.add_argument('--restore',action='store_true')
    args=p.parse_args()
    if not args.diagnostic:
        if not args.gate_report or json.loads(args.gate_report.read_text()).get('formal_ready') is not True:
            raise RuntimeError('Formal execution requires a passed, reviewed gate report')
    os.environ['RELL_INPUT_FINGERPRINT']=args.input_fingerprint
    repo=Path(__file__).resolve().parents[1]
    family='GGSNN-GMN' if args.model=='gmn' else 'GNN-s2v'
    sys.path.insert(0,str(repo/'Models'/family/'NeuralNetwork'))
    from core.config import get_config
    if args.model=='gmn':
        from core.gnn_model import GNNModel as Model
    else:
        from core.s2v_model import S2VModel as Model
    args.output.mkdir(parents=True,exist_ok=True)
    checkpoint=args.output/'checkpoints';checkpoint.mkdir(exist_ok=True)
    author_args=SimpleNamespace(dataset='one',outputdir=str(args.output),featuresdir=str(args.features_root),
        checkpointdir=str(checkpoint),num_epochs=16 if args.model=='gmn' else 5,
        model_type='matching',training_mode='pair',features_type='numerical' if args.model=='s2v-manual' else 'opc',
        network_type='annotations',max_num_vertices=200,random_embeddings=False,trainable_embeddings=False,
        embedding_matrix='/unused',max_instructions=200)
    config=get_config(author_args)
    # Upstream hardcodes /input/Dataset-1. Only replace the filesystem root.
    def relocate(obj):
        if isinstance(obj,dict):return {k:relocate(v) for k,v in obj.items()}
        if isinstance(obj,list):return [relocate(v) for v in obj]
        if isinstance(obj,str) and obj.startswith('/input/Dataset-1/'):
            return str(args.dataset_root/obj[len('/input/Dataset-1/'):])
        return obj
    config=relocate(config)
    config_path=args.output/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise RuntimeError('Existing output configuration differs')
    config_path.write_text(json.dumps(config,indent=2,sort_keys=True))
    import logging
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(),logging.FileHandler(str(args.output/'run.log'))])
    marker=args.output/'training_complete.json'
    identity={'model':args.model,'input_fingerprint':args.input_fingerprint,
              'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
              'formal':not args.diagnostic}
    if args.mode=='train':
        if marker.exists():
            if json.loads(marker.read_text())!=identity:raise RuntimeError('Completion identity mismatch')
            print('Already trained with identical config/input');return
        Model(config).model_train(args.restore)
        marker.write_text(json.dumps(identity,indent=2))
    else:
        if not marker.exists() or json.loads(marker.read_text())!=identity:
            raise RuntimeError('Matching completed independent training is required before evaluation')
        Model(config).model_test()
        (args.output/'inference_complete.json').write_text(json.dumps(identity,indent=2))


if __name__=='__main__':main()
