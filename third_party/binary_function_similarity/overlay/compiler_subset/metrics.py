"""Extension metrics: full MRR, repeated negative occurrences, positive-favoring ties."""
import numpy as np

def ranks_from_scores(positive,negative):
 positive=np.asarray(positive);negative=np.asarray(negative)
 if positive.ndim!=1 or negative.ndim!=2 or len(positive)!=len(negative):raise ValueError('Score shape mismatch')
 if not np.isfinite(positive).all() or not np.isfinite(negative).all():raise ValueError('Nonfinite score')
 return 1+np.sum(negative>positive[:,None],axis=1,dtype=np.int64)

def metrics(ranks,pool_size):
 ranks=np.asarray(ranks)
 if ranks.ndim!=1 or len(ranks)==0 or not np.issubdtype(ranks.dtype,np.integer) or np.any(ranks<1) or np.any(ranks>pool_size):raise ValueError('Invalid ranks')
 return {'queries':len(ranks),'pool_size':int(pool_size),'Recall_at_1':float(np.mean(ranks==1)),'MRR_full':float(np.mean(1.0/ranks)),'tie_rule':'positive_favoring_strict_greater','negative_occurrences':'with_replacement_counted_repeatedly'}

def validate_candidates(anchors,positive,negative,groups,eligible):
 a=np.asarray(anchors);p=np.asarray(positive);n=np.asarray(negative);g=np.asarray(groups);e=np.asarray(eligible,dtype=bool)
 if a.ndim!=1 or p.shape!=a.shape or n.ndim!=2 or len(n)!=len(a):raise ValueError('Candidate shape mismatch')
 for ids in [a,p,n]:
  if not np.issubdtype(ids.dtype,np.integer) or np.any(ids<0) or np.any(ids>=len(g)):raise ValueError('Candidate outside identity map')
  if not e[ids].all():raise ValueError('Candidate outside compiler subset')
 if np.any(a==p) or np.any(g[a]!=g[p]) or np.any(g[n]==g[a,None]):raise ValueError('Invalid positive or negative exclusion')
 return True
