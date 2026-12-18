"""Build the supplemental 2025 coupon panel without reading external marks."""
from HistoryTest import fit_set,forecast,books,assemble,FILES,save,read
from InstitutionInputs import official,cases
from Institutional import label
from pathlib import Path
import argparse,hashlib,json

def build(dest):
    dest.mkdir(exist_ok=True,parents=True)
    record=json.loads((FILES.parent/'Daily/Record.json').read_text('utf8'))
    arc=FILES/'NTNF_2025'
    from DataFiles import check_folder
    check_folder(arc)
    old,trades=assemble(FILES/'NTNF_2024')
    train=fit_set(old,books(trades))
    test,cash=assemble(arc,dest/'Reconcile25.csv')
    bank=books(cash)
    forecasted=forecast(train,test,bank,'Coupons25',dest)
    _,session=official('NTNF',2025)
    p=forecasted.merge(session,on=['u','m'],how='left',validate='1:1')
    assert p.session_n.notna().all()
    z=label(cases('Coupons25',p,bank))
    assert (z.session_n>=z.priced_n).all() and (z.session_q>=z.priced_q).all()
    save(z,dest/'Supplement.csv')
    print('Additional panel',len(z),z.u.nunique(),z.u.min(),z.u.max(),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    build(ap.parse_args().out)
