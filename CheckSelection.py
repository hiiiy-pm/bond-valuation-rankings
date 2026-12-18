"""Optional cross-check of WindowSelection against each issue, using the restricted history locally."""
from pathlib import Path
import argparse
import numpy as np
from DailySource import inputs, reference, KEY, score, panels, SUP
from WindowSelection import days
def audit(cases,extra,source,official=None):
    masks=days(SUP/'Summaries')
    base=inputs(cases,extra)
    marks,_=reference(source,official)
    z=score(base.merge(marks,on=KEY+['issue_type'],how='left',validate='1:1'))
    assert len(z)==8329 and z.pu.notna().all()
    for tag,g in panels(z):
        before=(g.priced_n>=3)&(g.priced_q>=30000)
        new=before&~g.before
        assert ((~g.before)|before).all()
        # Reconstruct changes from the part of the price move between quotes.
        lo=np.minimum(g.V,g.F)
        hi=np.maximum(g.V,g.F)
        difference=2*np.sign(g.F-g.V)*(np.clip((g.pu-g.c)*1000,lo,hi)-np.clip(g.raw,lo,hi))
        np.testing.assert_allclose(difference,g.gh-g.g0,atol=1.e-7,rtol=0.)
        d=g.groupby('u').size()
        m=before.groupby(g.u).sum()
        k=new.groupby(g.u).sum()
        avg=difference.where(before,0.).groupby(g.u).sum()/m.clip(lower=1)
        allocation=difference.where(new,0.).groupby(g.u).sum()/d
        exact=avg*k/d
        direct=(difference-avg.reindex(g.u).values).where(new,0.).groupby(g.u).mean()
        target=masks[masks.panel==tag].set_index('u')
        assert target.index.equals(d.index)
        for c,h in [('eligible',m),('added',k),('clock',allocation),('expected',exact),('sorting',direct)]:
            np.testing.assert_allclose(target[c],h,atol=1.e-7,rtol=0.)
        print(tag,len(g),len(d),k.sum(),allocation.mean(),exact.mean(),direct.mean())
    print("Checked all issue-level identities, group counts and daily effects.")
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('cases','extra','source','official'):
        p.add_argument('--'+arg,type=Path,required=(arg!='official'))
    audit(**vars(p.parse_args()))
