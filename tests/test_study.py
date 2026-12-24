"""Small, offline tests for paired comparisons and simulated interventions."""
import numpy as np
import pytest
from scripts.frozen_report import paired,sample_ids
from scripts.branches import branches,check,fingerprint


def test_task_samples_stay_in_suites():
    seeds, ids=sample_ids(3,4,10,100)
    assert seeds.shape==(100,3) and ids.shape==(100,40)
    assert seeds.min()==0 and seeds.max()==2
    assert np.all(ids//10==np.arange(40)[None,:]//10)
    np.testing.assert_array_equal(ids,sample_ids(3,4,10,100)[1])


def test_matched_bootstrap_and_masks():
    a=np.zeros((3,4,10,5),np.int8)
    b=np.ones_like(a)
    result=paired(a,b,reps=100)
    assert result['n']==600 and result['delta']==1 and result['bootstrap95']==[1.,1.]
    # Equal numbers of wins and losses, the net gain alone is uninformative.
    a[...,0:2]=1
    b[...,0:2]=0
    b[...,4]=0
    result=paired(a,b,reps=100)
    assert result['delta']==0 and result['a_only']==result['b_only']==240
    keep=np.zeros_like(a,dtype=bool)
    keep[...,0]=True
    selected=paired(a,b,keep,reps=100)
    assert selected['delta']==-1 and selected['n']==120 and selected['bootstrap95']==[-1.,-1.]
    with pytest.raises(ValueError):
        paired(a,b,np.zeros_like(keep))
    with pytest.raises(ValueError):
        paired(a,b[1:])


def test_branches_same_except_translation():
    u=np.random.default_rng(5).uniform(-1,1,(8,7))
    a=branches(u)
    np.testing.assert_array_equal(a[0],u)
    np.testing.assert_array_equal(a[4],u)
    np.testing.assert_array_equal(a[1,:,:2],-a[2,:,:2])
    np.testing.assert_allclose((a[1,:,:2]*u[:,:2]).sum(1),0,atol=1.e-7)
    np.testing.assert_allclose(np.linalg.norm(a[1,:,:2],axis=1),np.linalg.norm(u[:,:2],axis=1))
    np.testing.assert_array_equal(a[3,:,:3],0)
    for x in a:
        np.testing.assert_array_equal(x[:,3:],u[:,3:])
    record={k:np.zeros((5,3)) for k in ('before','rgb','state','sim','extra','controller')}
    record.update(early=np.zeros(5),ends=np.zeros(5),actions=a)
    assert check(record)==([],True)
    record['rgb'][1,1]=1
    record['early'][0]=23
    record['ends'][4]=1
    assert check(record)==(['rgb','early'],False)
    assert fingerprint(np.ones((2,3)))!=fingerprint(np.ones((3,2)))

def test_predictor_retrieval_and_ties():
    from scripts.branch_report import metrics
    equal=metrics(np.ones((3,19,4,4)))
    np.testing.assert_array_equal(equal['credit'], np.full((3,19,4),.25))
    assert (equal['gap']==0.).all()
    perfect=1.-np.eye(4)
    np.testing.assert_array_equal(metrics(perfect)['credit'],np.ones(4))
    np.testing.assert_array_equal(metrics(perfect)['gap'],np.ones(4))
    np.testing.assert_array_equal(metrics(np.roll(perfect,1,-2))['credit'], np.zeros(4))
    # Rows are predictions. Making one more candidate match endpoint 0 splits
    # that endpoint's credit and leaves all the other columns alone.
    perfect[1,0]=.9e-7
    np.testing.assert_array_equal(metrics(perfect)['credit'], [.5,1.,1.,1.])
    perfect[1,0]=1.1e-7
    np.testing.assert_array_equal(metrics(perfect)['credit'], [1.,1.,1.,1.])
    with pytest.raises(ValueError):
        metrics(np.zeros((4,3)))
    perfect[1,0]=np.nan
    with pytest.raises(ValueError):
        metrics(perfect)


def test_predictor_matched_sampling():
    from scripts.branch_report import resample
    keep=np.arange(160)%9!=0
    x=np.full((3,int(keep.sum())),.375)
    assert resample(x,keep)==[.375,.375]
    with pytest.raises(ValueError):
        resample(x[:,:-1],keep)

def test_extended_agreement_audits_same_starts():
    from scripts.extended import METHODS,summarize_scores
    x={m:np.zeros((3,4,10,45),np.int8) for m in METHODS}
    h={m:np.full(a.shape+(3,),'a') for m,a in x.items()}
    x['jepa'][0,1,2,8]=1
    h['jepa'][0,1,2,8,2]='b'
    r=summarize_scores(x,h)
    assert r['groups']['jepa']['episodes']==5400
    assert r['groups']['jepa']['by_seed']==[1,0,0]
    row=r['pairs']['jepa_minus_bc']
    assert row['by_id']['b_only']==1 and row['matched']['b_only']==0
    assert row['matched']['n']==5399 and row['by_id']['n']==5400


def test_linear_columns_match_saved_examples():
    from pathlib import Path
    folder=Path('runs/analysis')
    if not (folder/'linear.npz').is_file():
        pytest.skip('Build the branch dataset and linear control first')
    from scripts.branch_report import metrics
    import json
    result=json.loads((folder/'linear.json').read_text())
    with np.load(folder/'linear.npz') as a:
        for k,g in result['groups'].items():
            scores=metrics(a[k][:,:,0])
            assert scores['credit'].mean()==g['both']['credit']['mean']
            assert scores['correct'].mean()==g['both']['correct']['mean']
            assert scores['credit'].shape==(1,result['contexts'],4)
