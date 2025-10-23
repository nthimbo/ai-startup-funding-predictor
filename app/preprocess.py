from typing import List, Dict
import pandas as pd

FEATURE_ORDER = ["sector","stage","region","team_size","mrr_usd","growth_rate_pct","burn_usd","runway_months","pitch_quality"]

def to_dataframe(payload: Dict) -> pd.DataFrame:
    row = {k: payload.get(k) for k in FEATURE_ORDER}
    return pd.DataFrame([row])

def to_dataframe_batch(items: List[Dict]) -> pd.DataFrame:
    rows = [{k: d.get(k) for k in FEATURE_ORDER} for d in items]
    return pd.DataFrame(rows)
