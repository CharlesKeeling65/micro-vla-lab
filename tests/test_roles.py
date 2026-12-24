import numpy as np
import torch
from hardware.roles import corpus,scores,Language,MODELS


def test_role_pairing_and_no_overlapping_instruction():
    rows=corpus()
    assert [sum(r['group']==g for r in rows) for g in ['familiar','recombined','new_words']]==[48,16,16]
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['label']==0 and b['label']==1
        assert sorted(a['text'].split())==sorted(b['text'].split())
        assert a['first']!=b['first'] and a['order']==b['order']
    seen=[r for r in rows if r['group']=='familiar']
    old={(r['move'],r['stay']) for r in seen}
    assert all((r['move'],r['stay']) not in old for r in rows if r['group']!='familiar')


def test_pair_score_is_stricter_than_single():
    rows=corpus()
    ok=np.repeat(np.eye(2,dtype=bool)[None],5,0)
    always,first,ideal=[scores(ok,p,rows) for p in
               ([0]*80,[r['first'] for r in rows],[r['label'] for r in rows])]
    for i in [0,3,6]:
        u,v,w=always[i],first[i],ideal[i]
        assert 2*u['single_ok']==u['singles'] and u['both_ok']==0
        assert 2*v['both_ok']==v['pairs'] and v['four_ok']==0
        assert w['four_ok']==w['fours'] and w['both_ok']==w['pairs']


def test_gru_ignores_right_padding_and_respects_unsorted_lengths():
    torch.manual_seed(7)
    x=torch.randn(3,8,64)
    lengths=torch.tensor([5,8,4])
    p=torch.randn(3,64)
    for mode in MODELS:
        head=Language(mode)
        z=head(x,lengths,p)
        for i,n in enumerate(lengths):
            ref=head(x[i:i+1,:n],lengths[i:i+1],p[i:i+1])
            torch.testing.assert_close(z[i:i+1],ref)
        assert abs(sum(k.numel() for k in head.parameters())-5650)<60
