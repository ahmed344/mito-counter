"""Check whether any one chain changes a headline interval or label."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .posterior import statistics
from .reports import DRAW_INDEX


def assess(x: np.ndarray) -> dict:
    """Summarise leave-one-chain-out estimates. These overlap heavily."""
    if x.ndim != 2 or x.shape[0] != 4 or not np.isfinite(x).all():
        raise ValueError("Expected four complete chains for a contrast")
    full = statistics(x)
    checks = [statistics(np.delete(x, k, axis=0)) for k in range(4)]
    return dict(
        full_symbol=full['symbol'],
        full_delta=full['delta'],
        **{f'without_chain_{k+1}': v['symbol'] for k,v in enumerate(checks)},
        symbol_sensitive=any(v['symbol'] != full['symbol'] for v in checks),
        star_sensitive=any((v['symbol']=='*') != (full['symbol']=='*') for v in checks),
        sign_sensitive=any(v['delta']*full['delta'] < 0 for v in checks),
        min_delta=min(v['delta'] for v in checks),
        max_delta=max(v['delta'] for v in checks),
        min_HDI_low=min(v['HDI_low'] for v in checks),
        max_HDI_high=max(v['HDI_high'] for v in checks),
    )


def export(root: Path, rows: pd.DataFrame) -> dict:
    from .sampling import ROOT
    records=[]
    for path,batch in rows.groupby('trace_path'):
        with np.load(ROOT/path) as trace:
            values=trace['median_contrast']
            for row in batch.itertuples():
                result=assess(values[:,:,DRAW_INDEX[row.group]])
                if result['full_symbol']!=row.symbol or not np.isclose(result['full_delta'],row.delta):
                    raise ValueError(f'Unexpected chain order or stale draw archive {path}')
                records.append(dict(variant=row.variant,id=row.id,metric=row.metric,
                                    level=row.level,axis=row.axis,group=row.group,
                                    region=row.short_region,unit=row.unit,**result))
    frame=pd.DataFrame(records).sort_values(['variant','id'])
    tmp=root/'chain_sensitivity.csv.tmp'
    frame.to_csv(tmp,index=False)
    tmp.replace(root/'chain_sensitivity.csv')
    return {col:int(frame[col].sum()) for col in ['symbol_sensitive','star_sensitive','sign_sensitive']}
