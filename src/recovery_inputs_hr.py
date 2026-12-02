"""Heart rate based daytime inputs (TRIMP, late TRIMP, evening HR) vs the best Fitbit summary inputs.
Needs data/processed/d3/day_load.parquet (Cell G on HiPerGator). Run: python src/recovery_inputs_hr.py"""
import sys; sys.path.insert(0,'src')
import recovery_inputs as ri, numpy as np, pandas as pd
d=ri.load(False)
L=pd.read_parquet('data/processed/d3/day_load.parquet'); L['date']=pd.to_datetime(L.date)
L['trimp_log']=np.log1p(L.trimp); L['trimp_late_log']=np.log1p(L.trimp_late)
d=d.merge(L[['id','date','trimp_log','trimp_late_log','evening_hr']],on=['id','date'],how='left')
NEW=['trimp_log','trimp_late_log','evening_hr']
g=d.groupby('id')[NEW]; d[NEW]=((d[NEW]-g.transform('mean'))/g.transform('std')).clip(-4,4)
print('coverage on model days:',d[NEW].notna().mean().round(2).to_dict())
print(d[NEW+['calories','hr_zone_high','steps_prev']].corr().round(2).loc[NEW].to_string())
runs=[('base: sleep + energy + HR zones',['minutesAsleep','calories','hr_zone_high']),
      ('sleep + TRIMP',['minutesAsleep','trimp_log']),
      ('base + evening HR',['minutesAsleep','calories','hr_zone_high','evening_hr']),
      ('base + late TRIMP',['minutesAsleep','calories','hr_zone_high','trimp_late_log']),
      ('sleep + TRIMP + evening HR',['minutesAsleep','trimp_log','evening_hr']),
      ('base + TRIMP + evening HR',['minutesAsleep','calories','hr_zone_high','trimp_log','evening_hr'])]
rows=[];ses={}
for n,c in runs:
    r,s=ri.fit(d,n,c); rows.append(r); ses[n]=s
    print(f"{n:32s} BIC {r['BIC']:9.1f} phi {r['phi']:.3f} q {r['q']:.3f} HR RMSE {r['test_rmse_hr_nadir']:.4f} HRV RMSE {r['test_rmse_rmssd_mean']:.4f} effects {({k:round(v,3) for k,v in r['effects'].items()})}",flush=True)
base=ses[runs[0][0]]['hr_nadir']
for r in rows[1:]:
    v=ri.paired_bootstrap(ses[r['model']]['hr_nadir'],base); print(f"{r['model']:32s} HR MSE change vs base {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
