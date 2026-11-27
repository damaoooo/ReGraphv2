import numpy as np
import pytest
from compiler_subset.metrics import ranks_from_scores,metrics,validate_candidates

def test_positive_ties_and_repeated_occurrences():
 r=ranks_from_scores([.5,.5],[[.5,.6,.6],[.5,.4,.5]])
 assert r.tolist()==[3,1]
 assert metrics(r,4)['MRR_full']==pytest.approx(2/3)
 assert metrics(r,4)['Recall_at_1']==.5

def test_full_mrr_has_no_cutoff():
 assert metrics(np.array([10000]),10000)['MRR_full']==.0001

@pytest.mark.parametrize('value',[np.nan,np.inf,-np.inf])
def test_nonfinite_rejected(value):
 with pytest.raises(ValueError):ranks_from_scores([value],[[0]])

def test_exclusions_and_independent_pools():
 groups=np.array([0,0,1,2,3]);eligible=np.ones(5,dtype=bool)
 assert validate_candidates(np.array([0]),np.array([1]),np.array([[2,2]]),groups,eligible)
 assert validate_candidates(np.array([0]),np.array([1]),np.array([[3,4,3]]),groups,eligible)
 with pytest.raises(ValueError):validate_candidates(np.array([0]),np.array([1]),np.array([[1]]),groups,eligible)
 eligible[2]=False
 with pytest.raises(ValueError):validate_candidates(np.array([0]),np.array([1]),np.array([[2]]),groups,eligible)

def test_vector_ties_and_replacement():
 from compiler_subset.score_shared import vector_ranks
 v=np.array([[1,0],[1,0],[0,1],[-1,0]],dtype=np.float32)
 assert vector_ranks(v,np.array([0]),np.array([1]),np.array([[1,1,2,3]]),columns=2).tolist()==[1]
 assert vector_ranks(v,np.array([0]),np.array([2]),np.array([[1,1,2,3]]),columns=2).tolist()==[3]
