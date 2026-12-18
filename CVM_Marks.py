"""Optional reconstruction of the public CVM comparison inputs; omit individual IDs from exports."""
from pathlib import Path
import argparse,io,hashlib,zipfile,json,zlib,calendar
import numpy as np
import pandas as pd

def collapse(raw):
    cols='CNPJ_FUNDO CNPJ_FUNDO_CLASSE DT_COMPTC TP_APLIC TP_ATIVO TP_NEGOC TP_TITPUB CD_SELIC CD_ISIN DT_VENC QT_POS_FINAL VL_MERC_POS_FINAL'.split()
    d=pd.read_csv(io.BytesIO(raw),sep=';',encoding='latin1',dtype=str,keep_default_na=False,usecols=lambda x:x in cols)
    if 'CNPJ_FUNDO_CLASSE' not in d:
        d=d.rename(columns={'CNPJ_FUNDO':'CNPJ_FUNDO_CLASSE'})
    assert d.DT_COMPTC.nunique()==1
    end=d.DT_COMPTC.iat[0]
    assert end==str(pd.Timestamp(end)+pd.offsets.MonthEnd(0))[:10]
    typ={'100000':'LETRAS DO TESOURO NACIONAL','950199':'NOTAS DO TESOURO NACIONAL - SERIE F'}
    keep=(d.TP_APLIC=='Títulos Públicos')&(d.TP_ATIVO=='Título público federal')&(d.TP_NEGOC=='Para negociação')&d.CD_SELIC.isin(typ)&(d.TP_TITPUB==d.CD_SELIC.map(typ))
    a=d[keep].copy()
    a['id']=a.CNPJ_FUNDO_CLASSE.str.replace(r"[\s./-]+","",regex=True)
    for key,val in [('qty','QT_POS_FINAL'),('amount','VL_MERC_POS_FINAL')]:
        a[key]=pd.to_numeric(a[val].str.strip().str.replace(',','.',regex=False),errors='coerce')
    valid=(a.qty>0)&(a.amount>0)&np.isfinite(a.qty)&np.isfinite(a.amount)&a.id.str.fullmatch(r'\d{14}')&a.CD_ISIN.str.fullmatch(r'BR[A-Z0-9]{9}[0-9]')&pd.to_datetime(a.DT_VENC,format='%Y-%m-%d',errors='coerce').notna()&(a.DT_VENC>end)
    key=['CD_SELIC','DT_COMPTC','DT_VENC']
    g=a[valid].groupby(key+['CD_ISIN','id'],as_index=False)[['qty','amount']].sum()
    g['p']=g.amount/g.qty
    rows=[]
    for (code,u,m),b in g.groupby(key):
        if b.CD_ISIN.nunique()!=1 or b.id.nunique()<3:continue
        rows.append(dict(code=code,u=u,m=m,n_reports=len(b),median_price=b.p.median(),q25=b.p.quantile(.25),q75=b.p.quantile(.75),median_units=b.qty.median()))
    return rows

def obtain(root,out,private=False,sealed=None):
    log=[];rows=[]
    for t in pd.period_range("2023-07","2026-11",freq="M"):
        k=t.strftime('%Y%m')
        member='cda_fi_BLC_1_'+k+'.csv'
        url='https://dados.cvm.gov.br/dados/FI/DOC/CDA/DADOS/cda_fi_'+k+'.zip'
        if private and ('202601'<=k<='202606'):
            p=sealed/k
            hdr=json.loads(p.with_suffix('.json').read_text())
            compressed=p.with_suffix('.deflate').read_bytes()
            assert hashlib.sha256(compressed).hexdigest()==hdr['sha256']
            raw=zlib.decompress(compressed,-15)
            assert zlib.crc32(raw)==hdr['crc32']
        else:
            f=root/(member+'.zip')
            if not f.exists(): f=root/('cda_fi_'+k+'.zip')
            if f.exists():
                with zipfile.ZipFile(f) as z:raw=z.read(member)
            else:raw=(root/member).read_bytes()
            if private:
                meta=json.loads((root/(member+'.json')).read_text())
                assert hashlib.sha256(raw).hexdigest()==meta['member_sha256']
        part=collapse(raw)
        assert all(x['u'].replace('-','')[:6]==k for x in part)
        rows.extend(part)
        log.append(dict(period=k,url=url,member=member,sha256=hashlib.sha256(raw).hexdigest(),qualified=len(part)))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(log).to_csv(out/'CVM_sources.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'CVM_medians.csv',index=False,float_format='%.17g')
    print('CVM month files and aggregate prices:',len(log),len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    obtain(a.source,a.out)
