"""Date-balanced external scores from released daily aggregates."""
from price_model import *
def external(data,dest):
    rows=[]
    def emit(source,description,benchmark,n,days,g,alt):
        rows.append(dict(endpoint=source,comparison=description,benchmark=benchmark,n=n,dates=days,cash_gain=g,other_gain=alt))
    x=read(data/'FundScores.csv')
    for (s,b),q in x.groupby(['scope','benchmark']):
        np.testing.assert_allclose(q.mae_benchmark-q.mae_complex,q.gain,atol=1.e-8)
        emit('CVM 2024',s,b,q.bills.sum(),len(q),np.nan,q.gain.mean())
    x=read(data/'FundPairs.csv')
    for (s,b),q in x.groupby(['scope','benchmark']):
        np.testing.assert_allclose(q.cash_benchmark-q.cash_complex,q.cash_gain,atol=1.e-8)
        np.testing.assert_allclose(q.fund_benchmark-q.fund_complex,q.fund_gain,atol=1.e-8)
        emit('CVM 2024',s+' paired',b,q.n.sum(),len(q),q.cash_gain.mean(),q.fund_gain.mean())
        if s=='common' and b=='market':
            r=q[q.u!='2024-09-30']
            emit('CVM 2024','omit September',b,r.n.sum(),len(r),r.cash_gain.mean(),r.fund_gain.mean())
    x=read(data/'ReferenceMarks.csv')
    for s,q in x.groupby('endpoint'):
        emit(s+' 2026','all','market',q.matched.sum(),len(q),np.nan,q.gain.mean())
        emit(s+' 2026','paired','market',q.paired.sum(),len(q),q.cash.mean(),q.same.mean())
    save(pd.DataFrame(rows),dest/'External.csv')
