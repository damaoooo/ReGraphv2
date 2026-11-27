"""Run a baselines score.py (FSS / Catalog1 / vector) on ANOTHER list set, e.g. the remapped common-subset lists.

score.py hardcodes lists/cpu_seed42 + PUBLISHED.json of its root. This wrapper loads that score.py unchanged and only
replaces load_lists(dataset), so the lists come from <lists dir> and the row labels / groups from <keys.parquet>
(the FULL pool keys whose row space the lists use). Everything else, including the task and group checks, is score.py's.
usage: score_sig_on_lists.py <score.py> <lists dir> <keys.parquet> <dataset> <method> <features dir> <out dir> <pool> [threads]
"""
import importlib.util
import json
import sys
from pathlib import Path

score_py, lists, keys = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
spec = importlib.util.spec_from_file_location('score_mod', score_py)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def load_lists(dataset):
    man = json.loads((lists / 'MANIFEST.json').read_text())
    assert man['complete']
    return lists, man, json.loads((lists / 'summary.json').read_text()), keys


mod.load_lists = load_lists
sys.argv = [str(score_py)] + sys.argv[4:]
mod.main()
