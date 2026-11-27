#!/usr/bin/env python3
# S6: prepare hermessim/infer_<v>/ for coreutils inference with the model of variant v (model/main.py testing
# mode), the same way as ~/HermesSim-coreutils/scripts/make_infer_config.py: config.json = training config.json
# unchanged except outputdir/checkpoint_dir, checkpoint_19.pt (= last of 20 epochs) read from the training output dir.
# usage: make_infer.py <original|Oc>
import glob, hashlib, json, os, sys

H = "/artifact/rell/workspace/exp_inline/hermessim"
v = sys.argv[1]
train = glob.glob(f"{H}/outputs/e00_major_inline_{v}_sog/Output-sog-pcode_sog-*")
assert len(train) == 1, train
train = train[0]
ck = f"{train}/graph-ggnn-batch_pair-pcode_sog/checkpoint_19.pt"
assert os.path.exists(ck), ck
run = f"{H}/infer_{v}"
os.makedirs(f"{run}/coreutils", exist_ok=True)
cfg = json.load(open(f"{train}/config.json"))
cfg["outputdir"] = run
cfg["checkpoint_dir"] = train
json.dump(cfg, open(f"{run}/config.json", "w"))
feat = f"/artifact/rell/workspace/data/hermessim-inline/{v}/pcode_sog"
csv = f"/artifact/rell/workspace/exp_inline/s6_hermes/out/local_dbs/{v}/coreutils/testing_coreutils.csv"
infer = {
    "common": {"args": {"dataset": "one", "test_outdir": "coreutils", "featuresdir": feat,
                        "feature_json_name": "graph_func_dict_opc_True.pkl"}},
    "sog_coreutils": {
        "is_testing": True, "checkpoint_name": "checkpoint_19.pt",
        "args": {"outputdir": run}, "outputdir": run, "checkpoint_dir": train,
        "testing": {"infer_tasks": [[csv, f"{run}/coreutils/testing_coreutils.pkl"]],
                    "features_testing_path": f"{feat}/coreutils_testing/graph_func_dict_opc_True.pkl"}}}
json.dump(infer, open(f"{run}/infer.json", "w"), indent=1)
print(v, "checkpoint", ck, hashlib.sha256(open(ck, "rb").read()).hexdigest())
