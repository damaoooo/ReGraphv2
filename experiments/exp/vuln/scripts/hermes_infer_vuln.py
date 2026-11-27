#!/usr/bin/env python3
"""S12 HermesSim inference configs (as hermessim/make_infer.py): config.json = the training config of the arm
unchanged except outputdir / checkpoint_dir, checkpoint_19.pt; one infer.json per preprocessing group (vuln_<family>)
with that group's rows of hermes/testing_vuln_<arm>.csv.
usage: hermes_infer_vuln.py <original|Oc>   -> hermes/infer/<arm>/<family>/{config.json, infer.json, testing.csv}
"""
import glob
import hashlib
import json
import os
import sys

import pandas as pd

H = '/artifact/rell/workspace/exp/hermessim'
T = '/artifact/rell/workspace/exp/vuln/hermes'
v = sys.argv[1]
train = glob.glob(f'{H}/outputs/e00_major_r2_{v}_sog/Output-sog-pcode_sog-*')
assert len(train) == 1, train
train = train[0]
ck = f'{train}/graph-ggnn-batch_pair-pcode_sog/checkpoint_19.pt'
assert os.path.exists(ck), ck
groups = {'x': ['NETGEAR', 'TP-Link', 'openssl']} if v == 'Oc' else {
    'arm': ['NETGEAR_R7000', 'openssl_1.0.2d_arm32'], 'mips': ['TP-Link_Deco-M4', 'openssl_1.0.2d_mips32'],
    'x': ['openssl_1.0.2d_x86', 'openssl_1.0.2d_x64']}
csv = pd.read_csv(f'{T}/testing_vuln_{v}.csv')
for fam, pats in groups.items():
    run = f'{T}/infer/{v}/{fam}'
    os.makedirs(f'{run}/vuln', exist_ok=True)
    sub = csv[csv.idb_path.map(lambda p: any(x in p for x in pats))]
    sub.to_csv(f'{run}/testing.csv', index=False)
    cfg = json.load(open(f'{train}/config.json'))
    cfg['outputdir'], cfg['checkpoint_dir'] = run, train
    json.dump(cfg, open(f'{run}/config.json', 'w'))
    feat = f'{T}/pcode/{v}/pcode_sog'
    infer = {
        'common': {'args': {'dataset': 'one', 'test_outdir': 'vuln', 'featuresdir': feat,
                            'feature_json_name': 'graph_func_dict_opc_True.pkl'}},
        f'sog_vuln_{fam}': {
            'is_testing': True, 'checkpoint_name': 'checkpoint_19.pt',
            'args': {'outputdir': run}, 'outputdir': run, 'checkpoint_dir': train,
            'testing': {'infer_tasks': [[f'{run}/testing.csv', f'{run}/vuln/testing.pkl']],
                        'features_testing_path': f'{feat}/vuln_{fam}/graph_func_dict_opc_True.pkl'}}}
    json.dump(infer, open(f'{run}/infer.json', 'w'), indent=1)
    print(v, fam, len(sub), 'rows')
print(v, 'checkpoint', ck, hashlib.sha256(open(ck, 'rb').read()).hexdigest()[:16])
