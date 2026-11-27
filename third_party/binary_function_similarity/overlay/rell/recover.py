"""Audited repair operations; preserve prior gates, scores and failed attempts."""
import argparse
import json
from pathlib import Path
import time
from rell.fresh_pipeline import (ROOT, data_proof, digest, execution_provenance,
                                 fingerprint, read, write)


def refresh_gate(variant, filename="model_gate.repair.json"):
    output = ROOT / 'runs/fresh' / variant
    prior = read(output / 'model_gate.json')
    proof = data_proof(output)
    if prior['fresh_data_proof'] != proof or prior['input_fingerprint'] != fingerprint(proof):
        raise ValueError('Fresh input data changed; repair cannot rebind existing data')
    if prior['fresh_protocol_audit_sha256'] != digest(output / 'fresh_protocol_audit.json'):
        raise ValueError('Original fresh protocol audit changed')
    for report, expected in prior['implementation_smoke_evidence'].items():
        if digest(ROOT / 'reports' / report) != expected:
            raise ValueError('Original implementation evidence changed')
    evidence = {}
    for name in ['repair_host_tests.log', 'asm_streaming_scale.log', 'asm_parallel_exact.log']:
        path = ROOT / 'artifacts/repair' / name
        if not path.exists():
            raise ValueError('Missing repair validation: '+name)
        evidence[str(path.relative_to(ROOT))] = digest(path)
    repaired = {**prior, 'execution_provenance': execution_provenance(),
                'repair': {'previous_gate_sha256': digest(output / 'model_gate.json'),
                           'validation_log_sha256': evidence,
                           'changes': ['Exact author score row association; no inference/training change',
                                       'Sparse top200 opcode capacity: unused columns remain zero',
                                       'Reiterable custom Asm2vec corpus; unchanged scheduling count',
                                       'Multiprocessing author walks with exact serial RNG/cache replay']}}
    write(output / filename, repaired)
    print('Revalidated unchanged fresh data and repaired implementation:', variant, flush=True)


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('variant', choices=['original','Oc','O3'])
    parser.add_argument('--output-name', default='model_gate.repair.json')
    args=parser.parse_args()
    refresh_gate(args.variant, args.output_name)


if __name__=='__main__':main()
