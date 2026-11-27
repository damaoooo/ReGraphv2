"""Collect only completed, formally gated experiment metrics; keep nulls else."""
import csv
import json
from pathlib import Path
import pandas as pd


def collect():
    rows=[]
    for method,folder,config in [('GMN','gmn','matching/opcode200'),('GNN-s2v','s2v-opc','annotations/opcode200'),
                                ('Asm2vec','asm2vec','custom Gensim,10epochs'),('Catalog1','catalog1','signature128'),('FSS','fss','G+M(0,1,1)')]:
        for variant in ['original','Oc','O3']:
            directory=Path('runs/fresh')/variant/(folder+'_metrics')
            row={'method':method,'input':variant,'configuration':config,'status':'pending_data_or_quality_gates',
                 'MRR_at_10':None,'Recall_at_1':None,'AUC':None,'metrics_path':None}
            if (directory/'formal_gate.json').exists() and (directory/'metrics.csv').exists():
                gate=json.loads((directory/'formal_gate.json').read_text())
                if gate.get('formal_ready') is True and gate.get('provenance_policy') == 'fresh-binaries-ida9.4-v1.2':
                    frame=pd.read_csv(directory/'metrics.csv');xm=frame[frame.task=='XM']
                    for source,target in [('MRR@10','MRR_at_10'),('Recall@1','Recall_at_1'),('AUC','AUC')]:
                        values=xm[source].dropna() if source in xm else []
                        if len(values)==1:row[target]=float(values.iloc[0])
                    row.update(status='complete',metrics_path=str(directory/'metrics.csv'))
            rows.append(row)
    Path('reports/results.json').write_text(json.dumps(rows,indent=2)+'\n')
    with Path('reports/results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(rows)
    lines=['# Results','','Only completed, formally gated runs receive metrics. Values below summarize **XM**, with author pool101 and **MRR@10**, not full MRR. Full task tables remain linked by the machine-readable metrics_path.','','| Method | Input | Status | MRR@10 | Recall@1 | AUC |','|---|---|---|---:|---:|---:|']
    for r in rows:
        metric=lambda k:'—' if r[k] is None else '%.6f'%r[k]
        lines.append('| %s | %s | %s | %s | %s | %s |'%(r['method'],r['input'],r['status'],metric('MRR_at_10'),metric('Recall_at_1'),metric('AUC')))
    lines+=['','Approved v1.2 requires all three variants to start from user binaries and fresh IDA9.4 flowcharts, selections, and features. Completed metrics are reported above; unresolved cells remain pending or failed until repaired and validated.','','All prior runs/original protocol, merged-feature work, and released Catalog1/FSS signatures are reference-only/superseded. They cannot supply formal selections, features, or metrics. Reference tests remain useful as compatibility evidence, not experimental results.','','See reports/STATUS.md for active jobs. Only runs/fresh results with the v1.2 provenance gate are collected. Remote publication remains deferred.']
    Path('reports/RESULTS.md').write_text('\n'.join(lines)+'\n')
    return rows


if __name__=='__main__':collect()
