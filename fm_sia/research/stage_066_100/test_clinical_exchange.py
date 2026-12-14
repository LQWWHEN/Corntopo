"""Arithmetic checks for the clinical exchange diagnostic. No fitting or patient inputs."""
import numpy as np
from clinical_exchange import contrast, design, errors, summaries


def test_valid_pairs_and_axial_wrap():
    # The first two vectors encode axes 179 and 1 degrees.
    phase=np.deg2rad([358,2,90,45,180,220])
    y=np.stack((np.cos(phase),np.sin(phase)),axis=1)
    y[2]*=.01
    y[-1]=0.
    edges=design([1,2,2,4,5,6],['OD','OD','OD','OS','OS','OS'],y)
    i,j,keep=edges
    assert list(zip(i,j))==[(0,1),(0,2),(3,4),(3,5),(4,5)]
    assert keep.sum(axis=0).tolist()==[5,5,2,3]
    own,swapped,_=contrast(y,y,edges)
    np.testing.assert_allclose(own[keep],0.,atol=1e-12)
    np.testing.assert_allclose(swapped[0,2],2.,atol=1e-12)
    assert errors(np.zeros_like(y),y)[0,2]==90.
    constant=np.tile(y[0],(len(y),1))
    a,b,_=contrast(constant,y,edges)
    np.testing.assert_array_equal(a,b)


def test_patient_weighting():
    rng=np.random.default_rng(33)
    ids=np.repeat(np.arange(25),2)
    sides=['OD','OS']*25
    y=rng.normal(size=(50,2))
    fixed=np.ones_like(y)
    folds=[(ids,sides,y,{'perfect':y,'constant':fixed})]*3
    stats=summaries(folds,['constant','perfect'])
    assert stats['patients']==25 and len(stats['coverage'])==3
    assert all(v['ci95']==[0.,0.] for v in stats['metrics']['constant'].values())
    assert all(v['ci95'][0]>0 and v['positive']==3 for v in stats['metrics']['perfect'].values())


if __name__=='__main__':
    test_valid_pairs_and_axial_wrap()
    test_patient_weighting()
    print('EXCHANGE_ARITHMETIC_PASS')
