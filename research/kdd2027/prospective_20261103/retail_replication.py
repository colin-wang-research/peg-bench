#!/usr/bin/env python3
"""Frozen earlier-year UCI retail replication; forecasts precede each sales reveal.

Stages are deliberately separate: freeze -> develop -> evaluate.  The develop
stage does not aggregate test sales; model and selection artifacts are hashed
before evaluate opens the test period.  Run selftest before either real-data step.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import time

SEED = 20261103
N_BOOT = 19999
MODEL_ORDER = ('Seasonal', 'Ridge', 'LightGBM')
SAFETY_GRID = (1.0, 1.5, 2.0, 3.0)
FEE_GRID = (0.0, 0.1, 0.5, 1.0)
DATE_START = '2009-12-01'
TRAIN_LAST = '2010-08-31'
MAPPING_FIRST, MAPPING_LAST = '2010-09-01', '2010-09-15'
SELECTION_FIRST, SELECTION_LAST = '2010-09-16', '2010-09-30'
TEST_FIRST, TEST_LAST = '2010-10-01', '2010-11-30'
SOURCE_URL = 'https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip'
SOURCE_PAGE = 'https://archive.ics.uci.edu/dataset/502/online+retail+ii'


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x' if exclusive else 'w') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


def read_json(path):
    return json.loads(Path(path).read_text())


def environment():
    names = ('numpy', 'scipy', 'pandas', 'scikit-learn', 'lightgbm', 'openpyxl', 'psutil')
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    freeze = '\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}'
                               for d in importlib.metadata.distributions())) + '\n'
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                versions=versions, distributions=freeze,
                distributions_sha256=hashlib.sha256(freeze.encode()).hexdigest(),
                thread_env={k: os.getenv(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})


def protocol():
    return dict(
        experiment='PEG-Bench earlier-year same-merchant retail replication',
        status='frozen before data preparation and test inspection',
        source=dict(doi='10.24432/C5CG6D', dataset='UCI Online Retail II', license='CC BY 4.0',
                    official_page=SOURCE_PAGE, download=SOURCE_URL, worksheet='Year 2009-2010'),
        dates=dict(first=DATE_START, training_last=TRAIN_LAST,
                   mapping=[MAPPING_FIRST, MAPPING_LAST], selection=[SELECTION_FIRST, SELECTION_LAST],
                   test=[TEST_FIRST, TEST_LAST]),
        filters=dict(country='United Kingdom', cancel_invoice_prefix='C', positive_quantity=True,
                     positive_price=True, product_regex='^[0-9]{5}[A-Z]?$',
                     minimum_training_positive_sales_days=30, max_products=256,
                     selection='lexicographically first eligible product codes',
                     deduplicate=False, later_overlapping_year_excluded=True),
        model_order=list(MODEL_ORDER), seed=SEED,
        models=dict(Seasonal='same weekdays: observed sales t-7 plus t-6',
                    Ridge=dict(alpha=100, feature_standardization='training-only StandardScaler'),
                    LightGBM=dict(n_estimators=200, num_leaves=31, learning_rate=.05,
                                  min_child_samples=100, n_jobs=4, deterministic=True,
                                  force_col_wise=True, random_state=SEED)),
        features='28 completed days of product sales normalized by training mean plus weekday sine/cosine',
        target='normalized current-plus-next-day observed sales; no training target crosses Aug 31',
        predictions='negative predictions clipped to zero for both MSE and inventory decision evaluation',
        scaling='per-product mean daily training units over all calendar training days, including zero-sale days',
        mapping=dict(grid=list(SAFETY_GRID), criterion='mean normalized simulated product-day cost',
                     primary_fee=.1, tie_break='first safety in ascending grid', fixed_safety=1),
        selection=dict(candidates='3 models with frozen selected safety mappings',
                       mse='common dates Sep 16-29; Sep 30 lacks next-day label inside selection split',
                       utility='negative mean cost on all 15 selection decision dates',
                       tie_break=list(MODEL_ORDER), no_test_refit=True),
        ledger=dict(lead_days=1, start_onhand='ceil(2*training_scale) physical units', start_pending=0,
                    order='ceil(max(safety*normalized_forecast - available_units/scale,0)*scale)',
                    sequence=['receive prior pending once and clear', 'forecast and place order',
                              'reveal observed sales and sell min(available,sales)', 'update and charge costs'],
                    cost='0.05*normalized_ending_inventory + normalized_shortage + fee*I(order_units>0)',
                    resets='independent launch at mapping, selection, and test',
                    terminal='retain final onhand and pending; no salvage/demand credit; charge final order',
                    implementation='integer physical inventory and demand; normalize costs per product training mean'),
        primary_contrasts=[
            dict(id='A', left='LightGBM:selected', right='Ridge:selected', sign='cost(left)-cost(right)'),
            dict(id='B', left='utility-selected', right='MSE-selected', sign='cost(left)-cost(right); selection utility gain is its negative'),
            dict(id='C', left='LightGBM:selected', right='LightGBM:fixed', sign='cost(left)-cost(right)')],
        statistics=dict(primary_fee=.1, bootstrap_samples=N_BOOT, date_blocks=[7,14],
                        resampling='circular common date blocks; paired across all products and contrasts',
                        aggregation='equal product average each date, then equal date average',
                        pointwise_confidence=.95, bonferroni_family_size=3,
                        bonferroni_two_sided_quantiles=[.05/(2*3),1-.05/(2*3)],
                        resimulate_after_resampling=False, confidence_scope='fixed products and fitted policies'),
        sensitivities=dict(fees=list(FEE_GRID), actions='fixed paths; fee reweights ordering component only'),
        clarifications=[
            'Retain transaction rows: official dataset documentation inspected before freezing does not identify exact duplicates as data errors.',
            'Calendar weekday is encoded as sine/cosine, equivalent to a phase-shifted weekly feature; no product IDs added.',
            'Missing daily sales are zero in the observed-sales scenario, not inferred latent demand.',
            'Development XLSX scan discards rows outside development before quantity aggregation; test panel is built only after selection lock.',
            'MSE selection uses nonnegative clipped forecasts consistent with the existing task implementation.',
            'Two-day MSE excludes each evaluated split final day; decision accounting retains all days.',
            'Selection contrast is reported on cost scale and separately negated as utility gain.',
            'Identical selected candidate paths produce zero differences and degenerate intervals; this is no selection gain, not a coverage test.',
            'Earlier-year same merchant is an uninspected assessment path for this implementation, not a new merchant or general causal deployment evidence.'
        ])


def freeze(out, manuscript):
    out.mkdir(parents=True, exist_ok=True)
    p = protocol()
    p.update(frozen_utc=utc(), script_sha256=sha(__file__), manuscript=str(manuscript),
             manuscript_sha256=sha(manuscript))
    write_json(out / 'FROZEN_PROTOCOL.json', p, exclusive=True)
    write_json(out / 'environment_at_freeze.json', environment(), exclusive=True)
    print(json.dumps(dict(status='protocol_frozen', protocol_sha256=sha(out / 'FROZEN_PROTOCOL.json'))))


def check_frozen(out):
    p = read_json(out / 'FROZEN_PROTOCOL.json')
    if p['script_sha256'] != sha(__file__):
        raise RuntimeError('Script differs from frozen version; do not silently alter this experiment.')
    return p


def load_sales(xlsx, end, selected_products=None):
    """Build only the requested calendar; development never aggregates test rows."""
    import numpy as np
    import pandas as pd
    from openpyxl import load_workbook
    wb = load_workbook(xlsx, read_only=True, data_only=True)
    if 'Year 2009-2010' not in wb.sheetnames:
        raise ValueError(f'Expected official first-year worksheet, found {wb.sheetnames}')
    ws = wb['Year 2009-2010']
    it = ws.iter_rows(values_only=True)
    header = next(it)
    index = {str(x).strip(): i for i,x in enumerate(header)}
    col = dict(invoice=index['Invoice'], product=index['StockCode'], quantity=index['Quantity'],
               date=index['InvoiceDate'], price=index['Price'], country=index['Country'])
    dates = pd.date_range(DATE_START, end, freq='D')
    first = dates[0].date()
    last = dates[-1].date()
    sums = {}
    count = 0
    retained = 0
    products_set = set(selected_products) if selected_products is not None else None
    for row in it:
        count += 1
        dt = row[col['date']]
        if not isinstance(dt, datetime):
            continue
        day = dt.date()
        # Check period before using outcome quantity or other filtering fields.
        if day < first or day > last:
            continue
        code = str(row[col['product']]).strip()
        if products_set is not None and code not in products_set:
            continue
        if row[col['country']] != 'United Kingdom' or not re.fullmatch(r'[0-9]{5}[A-Z]?', code):
            continue
        invoice = str(row[col['invoice']]).upper()
        if invoice.startswith('C'):
            continue
        qty, price = row[col['quantity']], row[col['price']]
        if not isinstance(qty,(float,int)) or not isinstance(price,(float,int)) or qty <= 0 or price <= 0:
            continue
        if not float(qty).is_integer():
            raise ValueError('Physical unit quantity must be integer for this protocol.')
        key = ((day-first).days,code)
        sums[key] = sums.get(key,0) + int(qty)
        retained += 1
    wb.close()
    train_days = int(dates.searchsorted(pd.Timestamp(TRAIN_LAST))) + 1
    if selected_products is None:
        positive = {}
        for (t,code),q in sums.items():
            if t < train_days and q > 0:
                positive[code] = positive.get(code,0)+1
        eligible = sorted(k for k,v in positive.items() if v >= 30)
        products = eligible[:256]
        eligible_n = len(eligible)
    else:
        products = list(selected_products)
        eligible_n = None
    if not products:
        raise RuntimeError('No training-eligible products.')
    pidx = {p:i for i,p in enumerate(products)}
    sales = np.zeros((len(dates), len(products)), dtype=np.int64)
    for (t,code),q in sums.items():
        if code in pidx:
            sales[t,pidx[code]] = q
    scale = sales[:train_days].mean(axis=0)
    if np.any(scale <= 0):
        raise AssertionError('Training scales must be positive.')
    audit = dict(source_worksheet_rows=count, retained_rows_in_requested_period=retained,
                 requested_last_date=end, eligible_products=eligible_n, selected_products=len(products),
                 calendar_days=len(dates), training_days=train_days,
                 training_positive_days_min=int((sales[:train_days]>0).sum(0).min()),
                 no_deduplication=True)
    return dates, products, sales, scale, audit


def features(sales, scale, dates, start, stop):
    import numpy as np
    norm = sales / scale
    xs = []
    for t in range(start, stop):
        if t < 28:
            raise ValueError('Features require 28 completed days.')
        weekday = dates[t].dayofweek
        phase = np.tile([np.sin(2*np.pi*weekday/7), np.cos(2*np.pi*weekday/7)], (len(scale),1))
        xs.append(np.column_stack((norm[t-28:t].T,phase)))
    return np.stack(xs).astype(np.float64)


def simulate(sales, forecast, scale, safety, fee=.1):
    """One day lead; each forecast uses external histories and cannot see sales[t]."""
    import numpy as np
    sales = np.asarray(sales,dtype=np.int64)
    forecast = np.asarray(forecast,dtype=np.float64)
    scale = np.asarray(scale,dtype=np.float64)
    if sales.shape != forecast.shape or sales.shape[1] != len(scale):
        raise ValueError('Demand/forecast/scale dimensions disagree.')
    if np.any(sales < 0) or np.any(scale<=0) or np.any(~np.isfinite(forecast)) or np.any(forecast<0):
        raise ValueError('Nonnegative finite sales/forecast and positive scales required.')
    n, p = sales.shape
    onhand = np.ceil(2*scale).astype(np.int64)
    initial = onhand.copy()
    pending = np.zeros(p,dtype=np.int64)
    arr = {k:np.zeros((n,p),dtype=np.int64) for k in ('available_units','received_units','order_units','sold_units','shortage_units','ending_units')}
    for t in range(n):
        received = pending.copy()
        onhand += received
        pending[:] = 0  # Every previous order is received and cleared exactly once.
        available = onhand.copy()
        # Algebraic rewrite of ceil(max(sf - available/scale,0)*scale).
        order = np.ceil(np.maximum(safety*forecast[t]*scale-available,0)).astype(np.int64)
        sold = np.minimum(available,sales[t])
        shortage = sales[t]-sold
        onhand = available-sold
        pending = order.copy()
        for k,v in [('available_units',available),('received_units',received),('order_units',order),('sold_units',sold),('shortage_units',shortage),('ending_units',onhand)]:
            arr[k][t]=v
    if not np.array_equal(initial + arr['received_units'].sum(0)-arr['sold_units'].sum(0),onhand):
        raise AssertionError('Inventory conservation failed.')
    if not np.array_equal(arr['received_units'][1:],arr['order_units'][:-1]):
        raise AssertionError('One-day delivery failed.')
    holding=.05*arr['ending_units']/scale
    shortage=arr['shortage_units']/scale
    order_frequency=(arr['order_units']>0).astype(float)
    return dict(**arr,initial_units=initial,final_units=onhand.copy(),final_pending_units=pending.copy(),
                holding_cost=holding,shortage_cost=shortage,order_indicator=order_frequency,
                total_cost=holding+shortage+fee*order_frequency)


def split_indices(dates, first, last):
    import pandas as pd
    a=int(dates.searchsorted(pd.Timestamp(first)))
    b=int(dates.searchsorted(pd.Timestamp(last)))+1
    return a,b


def mse_for_split(sales, forecast, scale, a, b):
    import numpy as np
    # forecast is full aligned calendar, label stays strictly inside [a,b).
    target=(sales[a:b-1]+sales[a+1:b])/scale
    return float(np.mean((forecast[a:b-1]-target)**2))


def develop(xlsx, out):
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from lightgbm import LGBMRegressor
    p=check_frozen(out)
    if (out/'SELECTION_LOCK.json').exists():
        raise FileExistsError('Selection already locked; refusing to retrain.')
    tic=time.perf_counter()
    write_json(out/'INPUT_PROVENANCE.json',dict(input_path=str(xlsx.resolve()),input_sha256=sha(xlsx),
               input_bytes=xlsx.stat().st_size, source_url=SOURCE_URL,doi=p['source']['doi'],
               read_started_utc=utc(),protocol_sha256=sha(out/'FROZEN_PROTOCOL.json')),exclusive=True)
    dates,products,sales,scale,audit=load_sales(xlsx,SELECTION_LAST)
    np.savez_compressed(out/'development_panel.npz',dates=dates.strftime('%Y-%m-%d').to_numpy(dtype=str),
                        products=np.asarray(products),sales_units=sales,training_scale=scale)
    write_json(out/'development_data_audit.json',audit)
    train_end=split_indices(dates,DATE_START,TRAIN_LAST)[1]
    x=features(sales,scale,dates,28,len(dates))
    # t=train_end-1 is excluded: its two-day label would touch mapping data.
    xtrain=x[:train_end-29].reshape(-1,30)
    ytrain=((sales[28:train_end-1]+sales[29:train_end])/scale).reshape(-1)
    if xtrain.shape[0] != ytrain.size:
        raise AssertionError('Training index mismatch.')
    scaler=StandardScaler().fit(xtrain)
    models=dict(Ridge=Ridge(alpha=100),LightGBM=LGBMRegressor(n_estimators=200,num_leaves=31,
                learning_rate=.05,min_child_samples=100,n_jobs=4,random_state=SEED,
                verbosity=-1,deterministic=True,force_col_wise=True))
    (out/'models').mkdir(exist_ok=True)
    forecast=dict(Seasonal=np.zeros_like(sales,dtype=float))
    for t in range(28,len(dates)):
        forecast['Seasonal'][t]=(sales[t-7]+sales[t-6])/scale
    timings=[]
    flat=x.reshape(-1,30)
    for name,model in models.items():
        t0=time.perf_counter()
        model.fit(scaler.transform(xtrain) if name=='Ridge' else xtrain,ytrain)
        timings.append(dict(stage=f'{name}_fit',seconds=time.perf_counter()-t0))
        pred=np.maximum(model.predict(scaler.transform(flat) if name=='Ridge' else flat),0).reshape(len(dates)-28,len(products))
        forecast[name]=np.vstack([np.zeros((28,len(products))),pred])
    np.savez_compressed(out/'models/ridge.npz',coef=models['Ridge'].coef_,intercept=models['Ridge'].intercept_,
                        scaler_mean=scaler.mean_,scaler_scale=scaler.scale_)
    models['LightGBM'].booster_.save_model(str(out/'models/lightgbm.txt'))
    np.savez_compressed(out/'development_predictions.npz',**forecast)
    a,b=split_indices(dates,MAPPING_FIRST,MAPPING_LAST)
    grid=[]
    safeties={}
    for name in MODEL_ORDER:
        costs=[]
        for safety in SAFETY_GRID:
            path=simulate(sales[a:b],forecast[name][a:b],scale,safety)
            value=float(path['total_cost'].mean())
            costs.append(value)
            grid.append(dict(model=name,safety=safety,mean_cost=value,days=b-a))
        safeties[name]=SAFETY_GRID[int(np.argmin(costs))]
    pd.DataFrame(grid).to_csv(out/'mapping_grid.csv',index=False)
    a,b=split_indices(dates,SELECTION_FIRST,SELECTION_LAST)
    selection=[]
    for name in MODEL_ORDER:
        path=simulate(sales[a:b],forecast[name][a:b],scale,safeties[name])
        selection.append(dict(model=name,safety=safeties[name],mse=mse_for_split(sales,forecast[name],scale,a,b),
                              mean_cost=float(path['total_cost'].mean()),mse_dates=b-a-1,decision_dates=b-a))
    pd.DataFrame(selection).to_csv(out/'selection_metrics.csv',index=False)
    mse_id=MODEL_ORDER[int(np.argmin([r['mse'] for r in selection]))]
    utility_id=MODEL_ORDER[int(np.argmin([r['mean_cost'] for r in selection]))]
    frozen_artifacts=['FROZEN_PROTOCOL.json','INPUT_PROVENANCE.json','development_panel.npz',
                      'development_predictions.npz','development_data_audit.json','mapping_grid.csv',
                      'selection_metrics.csv','models/ridge.npz','models/lightgbm.txt']
    lock=dict(locked_utc=utc(),status='test data not yet aggregated or evaluated',
              selected_safeties=safeties,mse_selected_model=mse_id,utility_selected_model=utility_id,
              tie_break=list(MODEL_ORDER),artifacts={n:sha(out/n) for n in frozen_artifacts},
              n_training_labels=int(ytrain.size),training_feature_first='2009-12-29',
              training_label_last=TRAIN_LAST,model_source_sha256=sha(__file__),
              development_seconds=time.perf_counter()-tic,model_timings=timings)
    write_json(out/'SELECTION_LOCK.json',lock,exclusive=True)
    print(json.dumps(dict(status='selection_frozen_before_test',**{k:lock[k] for k in ['selected_safeties','mse_selected_model','utility_selected_model','development_seconds']})))


def bootstrap_contrasts(daily, blocks=(7,14), samples=N_BOOT, seed=SEED):
    import numpy as np
    daily=np.asarray(daily,dtype=float)
    n,k=daily.shape
    results=[]
    draws={}
    for block in blocks:
        rng=np.random.default_rng(np.random.SeedSequence([seed,block]))
        boot=np.empty((samples,k))
        for start in range(0,samples,256):
            size=min(256,samples-start)
            starts=rng.integers(0,n,size=(size,math.ceil(n/block)))
            ix=((starts[:,:,None]+np.arange(block))%n).reshape(size,-1)[:,:n]
            boot[start:start+size]=daily[ix].mean(1)
        limits=np.quantile(boot,[.025,.975,.05/(2*3),1-.05/(2*3)],axis=0)
        for j in range(k):
            results.append(dict(contrast='ABC'[j],block_days=block,dates=n,bootstrap_samples=samples,
                                mean_cost_difference=float(daily[:,j].mean()),pointwise_low=float(limits[0,j]),
                                pointwise_high=float(limits[1,j]),bonferroni_low=float(limits[2,j]),
                                bonferroni_high=float(limits[3,j]),family_size=3))
        draws[block]=boot
    return results,draws


def evaluate(xlsx,out):
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    import resource
    check_frozen(out)
    lock=read_json(out/'SELECTION_LOCK.json')
    for name,expected in lock['artifacts'].items():
        if sha(out/name)!=expected:
            raise RuntimeError(f'Frozen artifact changed: {name}')
    provenance=read_json(out/'INPUT_PROVENANCE.json')
    if sha(xlsx)!=provenance['input_sha256']:
        raise RuntimeError('Input source changed after selection.')
    write_json(out/'TEST_ACCESS.json',dict(started_utc=utc(),selection_lock_sha256=sha(out/'SELECTION_LOCK.json'),
              statement='Selection lock verified before first test aggregation'),exclusive=True)
    tic=time.perf_counter()
    dev=np.load(out/'development_panel.npz')
    dates,products,sales,scale,audit=load_sales(xlsx,TEST_LAST,dev['products'])
    if not np.array_equal(sales[:len(dev['sales_units'])],dev['sales_units']) or not np.array_equal(scale,dev['training_scale']):
        raise AssertionError('Development history differs when test period is opened.')
    np.savez_compressed(out/'test_panel.npz',dates=dates.strftime('%Y-%m-%d').to_numpy(dtype=str),
                        products=np.asarray(products),sales_units=sales,training_scale=scale)
    write_json(out/'test_data_audit.json',audit)
    a,b=split_indices(dates,TEST_FIRST,TEST_LAST)
    if b-a!=61:
        raise AssertionError('Test must contain 61 decision dates.')
    x=features(sales,scale,dates,a,b).reshape(-1,30)
    ridge=np.load(out/'models/ridge.npz')
    ridge_p=((x-ridge['scaler_mean'])/ridge['scaler_scale'])@ridge['coef']+ridge['intercept']
    booster=lgb.Booster(model_file=str(out/'models/lightgbm.txt'))
    forecast={
        'Ridge':np.maximum(ridge_p,0).reshape(b-a,len(products)),
        'LightGBM':np.maximum(booster.predict(x,num_threads=4),0).reshape(b-a,len(products)),
        'Seasonal':(sales[a-7:b-7]+sales[a-6:b-6])/scale}
    np.savez_compressed(out/'test_predictions.npz',**forecast)
    date_strings=dates[a:b].strftime('%Y-%m-%d').to_numpy(dtype=str)
    paths={}
    daily=[]
    terminal=[]
    metrics=[]
    aggregates=[]
    for name in MODEL_ORDER:
        target=(sales[a:b-1]+sales[a+1:b])/scale
        metrics.append(dict(model=name,mse=float(np.mean((forecast[name][:-1]-target)**2)),
                            label_dates=b-a-1,label_windows=int(target.size),decision_dates=b-a))
        for mode in ('fixed','selected'):
            safety=1.0 if mode=='fixed' else lock['selected_safeties'][name]
            key=f'{name}:{mode}'
            path=simulate(sales[a:b],forecast[name],scale,safety)
            paths[key]=path
            np.savez_compressed(out/f'path_{name}_{mode}.npz',**path)
            terminal.extend(dict(model=name,mapping=mode,product=code,safety=safety,
                                 final_onhand_units=int(path['final_units'][j]),final_pending_units=int(path['final_pending_units'][j]))
                            for j,code in enumerate(products))
            for fee in FEE_GRID:
                cost=path['holding_cost']+path['shortage_cost']+fee*path['order_indicator']
                aggregates.append(dict(model=name,mapping=mode,safety=safety,fee=fee,mean_cost=float(cost.mean()),
                                       holding=float(path['holding_cost'].mean()),shortage=float(path['shortage_cost'].mean()),
                                       ordering=float(fee*path['order_indicator'].mean()),dates=b-a,products=len(products)))
                for t,dt in enumerate(date_strings):
                    daily.append(dict(model=name,mapping=mode,safety=safety,fee=fee,date=dt,
                                      mean_cost=float(cost[t].mean()),holding=float(path['holding_cost'][t].mean()),
                                      shortage=float(path['shortage_cost'][t].mean()),
                                      ordering=float(fee*path['order_indicator'][t].mean())))
    pairs=[('LightGBM:selected','Ridge:selected'),
           (lock['utility_selected_model']+':selected',lock['mse_selected_model']+':selected'),
           ('LightGBM:selected','LightGBM:fixed')]
    deltas=np.column_stack([(paths[l]['total_cost']-paths[r]['total_cost']).mean(1) for l,r in pairs])
    intervals,draws=bootstrap_contrasts(deltas)
    for row in intervals:
        j='ABC'.index(row['contrast'])
        row.update(left=pairs[j][0],right=pairs[j][1],units='normalized cost per product-day; negative favors left')
    pd.DataFrame(intervals).to_csv(out/'paired_intervals.csv',index=False)
    pd.DataFrame(dict(date=date_strings,A=deltas[:,0],B=deltas[:,1],C=deltas[:,2])).to_csv(out/'paired_daily_differences.csv',index=False)
    for block,boot in draws.items():
        np.savez_compressed(out/f'bootstrap_block_{block}.npz',contrasts=np.asarray(['A','B','C']),means=boot)
    for filename,rows in [('prediction_metrics.csv',metrics),('test_aggregate.csv',aggregates),
                          ('test_daily.csv',daily),('terminal_inventory.csv',terminal)]:
        pd.DataFrame(rows).to_csv(out/filename,index=False)
    summary=dict(status='completed',completed_utc=utc(),products=len(products),test_dates=61,
                 model_selection=dict(mse=lock['mse_selected_model'],utility=lock['utility_selected_model'],
                                      same_model=lock['mse_selected_model']==lock['utility_selected_model']),
                 selected_safeties=lock['selected_safeties'],
                 mean_cost_differences={c:float(deltas[:,j].mean()) for j,c in enumerate('ABC')},
                 utility_selection_gain=float(-deltas[:,1].mean()),
                 primary_fee=.1,bootstrap_samples=N_BOOT,bootstrap_blocks=[7,14],
                 test_evaluation_seconds=time.perf_counter()-tic,
                 process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 scope='fixed fitted policies/products; earlier year at same merchant; observed-sales inventory simulation',
                 no_real_world_cost_savings_claim=True,no_test_tuning=True)
    write_json(out/'SUMMARY.json',summary,exclusive=True)
    write_json(out/'environment_at_completion.json',environment(),exclusive=True)
    files={str(f.relative_to(out)):dict(sha256=sha(f),bytes=f.stat().st_size)
           for f in sorted(out.rglob('*')) if f.is_file() and f.name!='MANIFEST.json'}
    write_json(out/'MANIFEST.json',dict(created_utc=utc(),script_path=str(Path(__file__).resolve()),
               script_sha256=sha(__file__),input=dict(path=str(xlsx.resolve()),sha256=sha(xlsx)),files=files),exclusive=True)
    print(json.dumps(summary))


def selftest(output=None):
    """Small synthetic full path including both learners, selection, and inference."""
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from lightgbm import LGBMRegressor
    rng=np.random.default_rng(SEED)
    dates=pd.date_range(DATE_START,TEST_LAST)
    sales=rng.poisson([2.,3.,4.,5.],size=(len(dates),4))
    train_end=split_indices(dates,DATE_START,TRAIN_LAST)[1]
    scale=sales[:train_end].mean(0)
    x=features(sales,scale,dates,28,len(dates))
    xt=x[:train_end-29].reshape(-1,30)
    y=((sales[28:train_end-1]+sales[29:train_end])/scale).reshape(-1)
    ss=StandardScaler().fit(xt)
    ridge=Ridge(alpha=100).fit(ss.transform(xt),y)
    lgb=LGBMRegressor(n_estimators=200,num_leaves=31,learning_rate=.05,min_child_samples=100,
                     n_jobs=2,random_state=SEED,verbosity=-1,deterministic=True,force_col_wise=True).fit(xt,y)
    flat=x.reshape(-1,30)
    predictions=dict(Ridge=np.maximum(ridge.predict(ss.transform(flat)),0).reshape(-1,4),
                     LightGBM=np.maximum(lgb.predict(flat),0).reshape(-1,4))
    for key in predictions:
        predictions[key]=np.vstack([np.zeros((28,4)),predictions[key]])
    a,b=split_indices(dates,TEST_FIRST,TEST_LAST)
    paths={name:simulate(sales[a:b],p[a:b],scale,1.5) for name,p in predictions.items()}
    d=(paths['LightGBM']['total_cost']-paths['Ridge']['total_cost']).mean(1)
    ci,draws=bootstrap_contrasts(np.column_stack([d,d*0,-d]),samples=199)
    report=dict(status='synthetic_pilot_pass',products=4,training_labels=len(y),test_dates=b-a,
                fitted_models=list(predictions),bootstrap_rows=len(ci),source_sha256=sha(__file__),utc=utc())
    if output:
        write_json(output,report)
    print(json.dumps(report))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['freeze','develop','evaluate','selftest'])
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--input',type=Path)
    ap.add_argument('--manuscript',type=Path,default=Path('arxiv_submission/research_design.tex'))
    args=ap.parse_args()
    if args.stage=='freeze':
        freeze(args.output,args.manuscript)
    elif args.stage=='selftest':
        selftest(args.output)
    else:
        if not args.input:
            ap.error('--input XLSX is required for real-data phases')
        if args.stage=='develop':
            develop(args.input,args.output)
        else:
            evaluate(args.input,args.output)


if __name__=='__main__':
    main()
