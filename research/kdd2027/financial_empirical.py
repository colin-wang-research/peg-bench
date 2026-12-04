#!/usr/bin/env python3
"""New chronological experiment on archived real LOB snapshots, not old tables.

See EMPIRICAL_PROTOCOL_20261015.md before interpreting any output. The input
availability caveat is deliberately retained even though features are lagged.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import resource
import time

import numpy as np
from scipy.signal import lfilter
from scipy.stats import spearmanr
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import torch
from torch import nn

from reference_replay import Decision, Mapping, MarketStep, replay

SEED = 20261015
HORIZONS = (5, 20, 50)
FAMILIES = ("sign", "threshold", "smoothing", "combined")
FEES = (0, 1, 3, 5, 10)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), msg, flush=True)


def load_days(source):
    days, audit = [], []
    for p in sorted(source.glob("*/time_bars.npz")):
        row = {"date": p.parent.name, "path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)}
        try:
            with np.load(p, allow_pickle=False) as z:
                ts, mid, lob = z["timestamps"], z["mid_prices"], z["lob"]
            assert len(ts) > 86000 and lob.shape == (len(ts), 4, 10, 2)
            assert np.all(np.diff(ts) == 1_000_000)
            assert np.all(np.isfinite(lob)) and np.all(np.isfinite(mid)) and np.all(mid > 0)
            # Only relative prices and current displayed quantities enter inputs.
            x = np.stack([lob[:, 0] * 1e4, np.log1p(np.maximum(lob[:, 2], 0))], axis=1).astype("float32")
            spread = np.maximum((lob[:, 3, 0, 1].astype(float) - lob[:, 3, 0, 0]) / mid * 1e4, 0)
            split = "train" if row["date"] <= "2025-10-02" else "val" if row["date"] <= "2025-10-04" else "test"
            row.update(status="included", split=split, states=len(ts), start_us=int(ts[0]), end_us=int(ts[-1]))
            days.append(dict(date=row["date"], split=split, ts=ts, mid=mid, x=x, spread=spread))
        except (ValueError, OSError, AssertionError, Exception) as e:
            # A failed complete-file read excludes that file, never its outcomes.
            row.update(status="excluded", reason=f"{type(e).__name__}: {e}")
        audit.append(row)
    assert [d["date"] for d in days] == [f"2025-09-{n}" for n in (28, 29, 30)] + [f"2025-10-{n:02}" for n in range(1, 9)]
    return days, audit


class Autoencoder(nn.Module):
    """Kairos-style small convolutional AE with a train-only 64-code EMA VQ."""
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(16, 32, 3, stride=(2, 1), padding=1), nn.GELU(),
                                 nn.Flatten(), nn.Linear(320, 32))
        self.expand = nn.Linear(32, 320)
        self.dec = nn.Sequential(nn.ConvTranspose2d(32, 16, 3, stride=(2, 1), padding=1, output_padding=(1, 0)),
                                 nn.GELU(), nn.Conv2d(16, 2, 3, padding=1))
        self.register_buffer("codebook", torch.zeros(64, 32))
        self.register_buffer("counts", torch.ones(64))
        self.register_buffer("sums", torch.zeros(64, 32))

    def quantize(self, z, update=False):
        dist = z.square().sum(1, keepdim=True) - 2 * z @ self.codebook.T + self.codebook.square().sum(1)
        ix = dist.argmin(1)
        q = self.codebook[ix]
        if update:
            with torch.no_grad():
                counts = torch.bincount(ix, minlength=64).to(z.dtype)
                sums = torch.zeros_like(self.sums).index_add_(0, ix, z)
                self.counts.mul_(.99).add_(counts, alpha=.01)
                self.sums.mul_(.99).add_(sums, alpha=.01)
                self.codebook.copy_(self.sums / self.counts.clamp_min(1e-5)[:, None])
        return q, ix

    def forward(self, x, vq):
        z = self.enc(x)
        if vq:
            q, _ = self.quantize(z, self.training)
            commitment = .25 * (z - q.detach()).square().mean()
            z = z + (q - z).detach()
        else:
            commitment = z.new_zeros(())
        r = self.dec(self.expand(z).reshape(-1, 32, 5, 2))
        return (r - x).square().mean() + commitment


def batches(n, size=256, shuffle=False):
    order = np.random.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, size):
        yield order[i:i + size]


@torch.no_grad()
def encode(ae, x):
    ae.eval()
    z, codes = [], []
    for b in batches(len(x), 2048):
        v = ae.enc(torch.from_numpy(x[b]))
        z.append(v.numpy())
        codes.append(ae.quantize(v)[1].numpy())
    return np.concatenate(z), np.concatenate(codes)


class SequenceRegressor(nn.Module):
    def __init__(self, discrete):
        super().__init__()
        self.discrete = discrete
        self.project = nn.Embedding(64, 32) if discrete else nn.Linear(32, 32)
        self.position = nn.Parameter(torch.randn(1, 64, 32) * .02)
        layer = nn.TransformerEncoderLayer(32, 4, 128, .1, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(32, 3)

    def forward(self, x):
        h = self.body(self.project(x) + self.position)
        return self.head(self.norm(h.mean(1)))


def indices(d, step):
    return np.arange(64, len(d["mid"]) - max(HORIZONS), step)


def target(d, ix):
    return np.column_stack([(d["mid"][ix + h] / d["mid"][ix] - 1) * 1e4 for h in HORIZONS]).astype("float32")


def tabular(d, ix):
    flat = d["x"].reshape(len(d["x"]), -1)
    c = np.vstack([np.zeros((1, flat.shape[1])), np.cumsum(flat, axis=0, dtype=float)])
    trailing = (c[ix] - c[ix - 16]) / 16
    price = d["mid"]
    ret = np.column_stack([(price[ix - 1] / price[ix - 1 - h] - 1) * 1e4 for h in (1, 5, 20, 60)])
    return np.column_stack([flat[ix - 1], trailing, ret]).astype("float32")


def sequence_batch(days, samples, field):
    values = [days[int(di)][field][int(ix) - 64:int(ix)] for di, ix in samples]
    return torch.from_numpy(np.stack(values))


@torch.no_grad()
def sequence_predict(model, days, samples, field):
    model.eval()
    return np.concatenate([model(sequence_batch(days, samples[b], field)).numpy() for b in batches(len(samples), 512)])


def positions(pred, family, threshold, rho):
    q = np.sign(pred)
    if family in {"threshold", "combined"}:
        q[np.abs(pred) <= threshold] = 0
    if family in {"smoothing", "combined"}:
        q = lfilter([1 - rho], [1, -rho], q)
    return q


def ledger(d, ix, pred, h, family, threshold, rho, fee):
    q = positions(pred, family, threshold, rho)
    mid, end = d["mid"][ix], d["mid"][ix + h]
    dq = np.diff(np.r_[0., q])
    gross = q * (end - mid)
    trade = np.abs(dq) * mid
    half_spread = d["spread"][ix - 1] / 2
    spread_cost = trade * half_spread / 1e4
    terminal_notional = abs(q[-1]) * end[-1]
    terminal_spread = terminal_notional * d["spread"][ix[-1] + h - 1] / 2e4
    linear = (trade.sum() + terminal_notional) * fee / 1e4
    net = gross.sum() - spread_cost.sum() - terminal_spread - linear
    market_hash = hashlib.sha256(np.column_stack([d["ts"][ix], d["ts"][ix + h], mid, end]).tobytes()).hexdigest()
    activity = float(np.mean(np.abs(q) > 1e-8))
    stats = dict(date=d["date"], intervals=len(ix), market_sha256=market_hash,
                 gross_pnl=float(gross.sum()), linear_fees=float(linear), spread_cost=float(spread_cost.sum() + terminal_spread),
                 net_pnl=float(net), fee_only_pnl=float(gross.sum() - linear),
                 traded_notional=float(trade.sum() + terminal_notional), turnover_btc=float(np.abs(dq).sum() + abs(q[-1])),
                 trades=int(np.count_nonzero(np.abs(dq) > 1e-8) + (abs(q[-1]) > 1e-8)),
                 active_fraction=activity, mean_absolute_position=float(np.abs(q).mean()),
                 first_decision_us=int(d["ts"][ix[0]]), final_mark_us=int(d["ts"][ix[-1] + h]))
    arrays = dict(timestamp_us=d["ts"][ix], next_timestamp_us=d["ts"][ix + h], mid=mid, next_mid=end,
                  prediction_bps=pred, position=q, position_change=dq, gross_pnl=gross,
                  traded_notional=trade, lagged_half_spread_bps=half_spread,
                  terminal_notional=np.array(terminal_notional), terminal_spread_cost=np.array(terminal_spread))
    return stats, arrays


def reference_check(d, ix, pred, h, family, threshold, rho, expected):
    # Independent scalar cash ledger validates the fee-only vectorized path.
    rows = (MarketStep(Decision("BTCUSDT", int(d["ts"][i]) * 1000, int(d["ts"][i - 1]) * 1000,
                                float(d["mid"][i]), float(p)), int(d["ts"][i + h]) * 1000, float(d["mid"][i + h])) for i, p in zip(ix, pred))
    result = replay(rows, mapping=Mapping(family, threshold, rho), fee_bps=3).summary()
    assert np.isclose(result["net_pnl"], expected["fee_only_pnl"], atol=1e-5, rtol=1e-8), (result, expected)
    assert np.isclose(result["turnover_units"], expected["turnover_btc"], atol=1e-7)
    return dict(date=d["date"], family=family, horizon=h, scalar_net=result["net_pnl"], vector_net=expected["fee_only_pnl"])


def paired_results(daily, out):
    test_dates = sorted({r["date"] for r in daily})
    assert len(test_dates) == 4
    lookup = {(r["horizon"], r["model"], r["family"], r["fee_bps"], r["date"]): r for r in daily}
    rng = np.random.default_rng(SEED)
    results = []
    for h in HORIZONS:
        contrasts = [("VQ64", "LightGBM", f) for f in FAMILIES] + [("VQ64", "Continuous-AE", "combined")]
        for b, a, family in contrasts:
            ar = [lookup[h, a, family, 3, dt] for dt in test_dates]
            br = [lookup[h, b, family, 3, dt] for dt in test_dates]
            assert [r["market_sha256"] for r in ar] == [r["market_sha256"] for r in br]
            delta = np.array([y["net_pnl"] - x["net_pnl"] for x, y in zip(ar, br)])
            for block in (1, 2):
                starts = rng.integers(0, 4, (19999, 4 // block))
                ids = ((starts[:, :, None] + np.arange(block)) % 4).reshape(-1, 4)
                boot = delta[ids].mean(1)
                ci = np.quantile(boot, [.025, .975])
                fam = np.quantile(boot, [.025 / 15, 1 - .025 / 15])
                results.append(dict(horizon=h, family=family, model_b=b, model_a=a, fee_bps=3,
                                    block_length_days=block, n_days=4, mean_daily_difference=float(delta.mean()),
                                    pointwise_low=float(ci[0]), pointwise_high=float(ci[1]),
                                    family_low=float(fam[0]), family_high=float(fam[1]), family_size=15,
                                    daily_differences=json.dumps(delta.tolist())))
    write_csv(out / "paired_comparisons.csv", results)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output
    (out / "models").mkdir()
    (out / "predictions").mkdir()
    (out / "paths").mkdir()
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    dump(out / "RUN_START.json", dict(seed=SEED, utc=datetime.now(timezone.utc).isoformat(),
                                     source=str(args.source), script_sha256=sha(__file__), protocol_sha256=sha(Path(__file__).with_name("EMPIRICAL_PROTOCOL_20261015.md"))))
    days, audit = load_days(args.source)
    dump(out / "data_audit.json", audit)
    log("data read: " + str([(d["date"], d["split"]) for d in days]))
    raw = np.concatenate([d["x"][::10] for d in days if d["split"] == "train"])
    mean = raw.mean(0, dtype=float).astype("float32")
    std = np.maximum(raw.std(0, dtype=float), 1e-4).astype("float32")
    np.savez_compressed(out / "models/preprocessing.npz", mean=mean, std=std)
    for d in days:
        d["x"] = np.clip((d["x"] - mean) / std, -8, 8).astype("float32")
    ae_train = np.concatenate([d["x"][::10] for d in days if d["split"] == "train"])
    ae = Autoencoder()
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    training_log, timings = [], []
    tic = time.perf_counter()
    for vq in (False, True):
        if vq:
            z, _ = encode(ae, ae_train)
            km = MiniBatchKMeans(64, random_state=SEED, batch_size=2048, n_init=3).fit(z)
            ae.codebook.copy_(torch.from_numpy(km.cluster_centers_))
            ae.sums.copy_(ae.codebook)
            ae.counts.fill_(1)
        for epoch in range(1, 3):
            ae.train()
            losses = []
            for b in batches(len(ae_train), 256, True):
                opt.zero_grad()
                loss = ae(torch.from_numpy(ae_train[b]), vq)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            row = dict(stage="VQ" if vq else "AE", epoch=epoch, train_loss=float(np.mean(losses)))
            training_log.append(row)
            log(str(row))
    timings.append(dict(component="tokenizer_training", seconds=time.perf_counter() - tic, samples=len(ae_train)))
    torch.save(ae.state_dict(), out / "models/tokenizer.pt")
    tic = time.perf_counter()
    for d in days:
        d["latent"], d["code"] = encode(ae, d["x"])
    timings.append(dict(component="all_snapshot_encoding", seconds=time.perf_counter() - tic, samples=sum(len(d["x"]) for d in days)))
    dump(out / "code_usage.json", {split: np.bincount(np.concatenate([d["code"] for d in days if d["split"] == split]), minlength=64).tolist() for split in ("train", "val", "test")})
    samples = {}
    yy, xx = {}, {}
    for split in ("train", "val", "test"):
        tuples, labels, features = [], [], []
        for di, d in enumerate(days):
            if d["split"] != split:
                continue
            ix = indices(d, 10 if split == "train" else 5)
            d["ix"] = ix
            tuples.extend((di, int(i)) for i in ix)
            labels.append(target(d, ix))
            features.append(tabular(d, ix))
        samples[split], yy[split], xx[split] = np.array(tuples), np.concatenate(labels), np.concatenate(features)
    pred = {split: {} for split in ("val", "test")}
    scaler = StandardScaler().fit(xx["train"])
    ridge = Ridge(alpha=100)
    tic = time.perf_counter()
    ridge.fit(scaler.transform(xx["train"]), yy["train"])
    timings.append(dict(component="Ridge_training", seconds=time.perf_counter() - tic, samples=len(xx["train"])))
    with (out / "models/ridge.pkl").open("wb") as f:
        pickle.dump((scaler, ridge), f)
    for split in pred:
        pred[split]["Ridge"] = ridge.predict(scaler.transform(xx[split]))
    models = []
    tic = time.perf_counter()
    for j, h in enumerate(HORIZONS):
        model = lgb.LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=.05, min_child_samples=100,
                                  reg_lambda=1, n_jobs=4, random_state=SEED, verbosity=-1, deterministic=True, force_col_wise=True)
        model.fit(xx["train"], yy["train"][:, j])
        model.booster_.save_model(str(out / f"models/lightgbm_h{h}.txt"))
        models.append(model)
    timings.append(dict(component="LightGBM_training_3_heads", seconds=time.perf_counter() - tic, samples=len(xx["train"])))
    for split in pred:
        pred[split]["LightGBM"] = np.column_stack([m.predict(xx[split]) for m in models])
    log("tabular models fitted")
    ymean, ystd = yy["train"].mean(0), yy["train"].std(0)
    np.savez(out / "models/target_scaler.npz", mean=ymean, std=ystd)
    for name, field in (("VQ64", "code"), ("Continuous-AE", "latent")):
        torch.manual_seed(SEED)
        model = SequenceRegressor(field == "code")
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
        train_y = (yy["train"] - ymean) / ystd
        best = float("inf")
        tic = time.perf_counter()
        for epoch in range(1, 5):
            model.train()
            losses = []
            for b in batches(len(samples["train"]), 256, True):
                opt.zero_grad()
                yp = model(sequence_batch(days, samples["train"][b], field))
                loss = (yp - torch.from_numpy(train_y[b])).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                opt.step()
                losses.append(float(loss.detach()))
            pv = sequence_predict(model, days, samples["val"][::4], field)
            vm = float(np.mean((pv - (yy["val"][::4] - ymean) / ystd) ** 2))
            if vm < best:
                best = vm
                torch.save(model.state_dict(), out / f"models/{name}.pt")
            training_log.append(dict(stage=name, epoch=epoch, train_loss=float(np.mean(losses)), val_loss=vm))
            log(str(training_log[-1]))
        timings.append(dict(component=name + "_training", seconds=time.perf_counter() - tic,
                            samples=len(samples["train"]), parameters=sum(p.numel() for p in model.parameters())))
        model.load_state_dict(torch.load(out / f"models/{name}.pt", weights_only=True))
        for split in pred:
            tic = time.perf_counter()
            pred[split][name] = sequence_predict(model, days, samples[split], field) * ystd + ymean
            timings.append(dict(component=f"{name}_{split}_sequence_inference", seconds=time.perf_counter() - tic, samples=len(samples[split])))
    dump(out / "training_log.json", training_log)
    # Predictions are frozen before any test PnL or ranking is calculated.
    for split in pred:
        np.savez_compressed(out / f"predictions/{split}.npz", samples=samples[split], targets_bps=yy[split],
                            **{name: a for name, a in pred[split].items()})
    log("all predictions saved; starting mappings")
    for split in pred:
        for di, d in enumerate(days):
            if d["split"] == split:
                d["pred"] = {n: p[samples[split][:, 0] == di] for n, p in pred[split].items()}
    metrics = []
    for split in pred:
        for name, p in pred[split].items():
            for j, h in enumerate(HORIZONS):
                metrics.append(dict(split=split, model=name, horizon=h, n=len(p),
                                    mse_bps2=float(np.mean((p[:, j] - yy[split][:, j]) ** 2)),
                                    rank_ic=float(spearmanr(p[:, j], yy[split][:, j]).statistic),
                                    directional_accuracy=float(np.mean((p[:, j] > 0) == (yy[split][:, j] > 0)))))
    write_csv(out / "predictive_metrics.csv", metrics)
    selections, val_grid, daily, checks = [], [], [], []
    for name in pred["val"]:
        for j, h in enumerate(HORIZONS):
            vals = pred["val"][name][:, j]
            thresholds = sorted(set([0.] + [float(x) for x in np.quantile(np.abs(vals), [.5, .75, .9, .95])]))
            for family in FAMILIES:
                options = []
                for th in thresholds if family in {"threshold", "combined"} else [0.]:
                    for rho in (0., .5, .9, .99) if family in {"smoothing", "combined"} else [0.]:
                        pnl = []
                        for d in days:
                            if d["split"] != "val":
                                continue
                            take = np.flatnonzero((d["ix"] - d["ix"][0]) % h == 0)
                            st, _ = ledger(d, d["ix"][take], d["pred"][name][take, j], h, family, th, rho, 3)
                            pnl.append(st["net_pnl"])
                        row = dict(model=name, horizon=h, family=family, threshold_bps=th, rho=rho, validation_mean_pnl=float(np.mean(pnl)))
                        val_grid.append(row)
                        options.append(row)
                chosen = sorted(options, key=lambda r: (-r["validation_mean_pnl"], r["threshold_bps"], r["rho"]))[0]
                selections.append(chosen)
                for d in days:
                    if d["split"] != "test":
                        continue
                    take = np.flatnonzero((d["ix"] - d["ix"][0]) % h == 0)
                    ix, p = d["ix"][take], d["pred"][name][take, j]
                    for fee in FEES:
                        st, arr = ledger(d, ix, p, h, family, chosen["threshold_bps"], chosen["rho"], fee)
                        daily.append(dict(model=name, horizon=h, family=family, fee_bps=fee, **st))
                        if fee == 3:
                            checks.append(reference_check(d, ix, p, h, family, chosen["threshold_bps"], chosen["rho"], st))
                            np.savez_compressed(out / f"paths/{name}_h{h}_{family}_{d['date']}.npz", **arr)
    write_csv(out / "mapping_selection.csv", selections)
    write_csv(out / "validation_mapping_grid.csv", val_grid)
    write_csv(out / "daily_results.csv", daily)
    dump(out / "scalar_ledger_checks.json", checks)
    aggregate = []
    for name in pred["val"]:
        for h in HORIZONS:
            for family in FAMILIES:
                for fee in FEES:
                    rows = [r for r in daily if (r["model"], r["horizon"], r["family"], r["fee_bps"]) == (name, h, family, fee)]
                    fields = ("gross_pnl", "net_pnl", "linear_fees", "spread_cost", "fee_only_pnl", "turnover_btc", "trades", "active_fraction", "mean_absolute_position")
                    aggregate.append(dict(model=name, horizon=h, family=family, fee_bps=fee, n_days=4,
                                          **{f"mean_daily_{f}": float(np.mean([r[f] for r in rows])) for f in fields}))
    write_csv(out / "aggregate_results.csv", aggregate)
    baselines = []
    for d in days:
        if d["split"] != "test":
            continue
        for h in HORIZONS:
            ix = d["ix"][(d["ix"] - d["ix"][0]) % h == 0]
            for fee in FEES:
                for name, p in (("No-trade", np.zeros(len(ix))), ("Buy-hold-one-BTC", np.ones(len(ix)))):
                    st, _ = ledger(d, ix, p, h, "sign", 0, 0, fee)
                    baselines.append(dict(model=name, horizon=h, fee_bps=fee, **st))
    write_csv(out / "baselines_daily.csv", baselines)
    paired_results(daily, out)
    dump(out / "timings.json", timings)
    write_csv(out / "timings.csv", timings)
    dump(out / "RUN_COMPLETE.json", dict(status="real archived-snapshot experiment completed", utc=datetime.now(timezone.utc).isoformat(),
                                        elapsed_seconds=time.perf_counter() - started, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                        versions=dict(numpy=np.__version__, torch=torch.__version__, lightgbm=lgb.__version__),
                                        training_samples=len(samples["train"]), validation_samples=len(samples["val"]), test_samples=len(samples["test"]),
                                        daily_records=len(daily), scalar_checks=len(checks),
                                        scope="new 5/2/4-day split; archived snapshot availability unverified; four test days; no original December replication"))
    log("complete " + str(out))


if __name__ == "__main__":
    main()
