"""Unattended, resumable training: ``python -m rb3charts.training.run``.

Safe to start repeatedly (Task Scheduler / a loop): it resumes from ``last.pt``,
stops cleanly at ``--hours`` or on Ctrl+C, and only ever writes checkpoints
atomically. Deterministic given ``--seed`` and the same data and hardware.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..chart_tokens import PAD
from .data import ChartDataset, collate, read_manifest
from .model import ChartModel


def _save(path, state):
    tmp = Path(str(path)+".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _lr(step, args):
    if step < args.warmup:
        return args.lr*(step+1)/args.warmup
    progress = min(1.0, (step-args.warmup)/max(1, args.total_steps-args.warmup))
    return args.lr*(.05+.95*.5*(1+math.cos(math.pi*progress)))


def _batch(dataset, rng, size, device, window):
    samples = [dataset.sample(int(rng.integers(0, len(dataset))), rng) for _ in range(size)]
    return [t.to(device) for t in collate(samples)]


@torch.no_grad()
def evaluate(model, dataset, device, batches, batch_size, seed):
    model.eval()
    rng = np.random.default_rng(seed)
    loss = correct = count = 0
    for _ in range(batches):
        feats, mask, toks = _batch(dataset, rng, batch_size, device, dataset.window)
        logits = model(feats, mask, toks[:, :-1])
        target = toks[:, 1:]
        valid = target != PAD
        loss += F.cross_entropy(logits.transpose(1, 2), target, ignore_index=PAD, reduction="sum").item()
        correct += ((logits.argmax(-1) == target) & valid).sum().item()
        count += valid.sum().item()
    model.train()
    return {"val_loss": loss/max(1, count), "val_token_accuracy": correct/max(1, count)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--hours", type=float, default=8.0, help="Wall-clock budget for this invocation")
    p.add_argument("--total-steps", type=int, default=200_000, help="Schedule length across all invocations")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--window-beats", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--checkpoint-minutes", type=float, default=10)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-batches", type=int, default=50)
    p.add_argument("--device", default="auto")
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--init-from", type=Path, default=None, help="Start a fresh run from a pretrained checkpoint (fine-tuning)")
    args = p.parse_args(argv)

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(args.manifest)
    train = ChartDataset([r for r in rows if r["split"] == "train"], args.window_beats)
    val = ChartDataset([r for r in rows if r["split"] == "val"], args.window_beats)
    if not len(train):
        raise SystemExit("Manifest has no train rows")
    feature_dim = int(np.load(train.rows[0]["features"])["mel"][:1].reshape(1, -1).shape[1])
    model = ChartModel(feature_dim, d_model=args.d_model, max_beats=args.window_beats+8).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01, betas=(.9, .95))
    step, best, rng_state = 0, float("inf"), None
    last = args.out/"last.pt"
    if last.is_file():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, best, rng_state = state["step"], state["best_val_loss"], state["rng"]
        print(f"Resumed at step {step}")
    elif args.init_from:
        init = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(init["model"])
        print(f"Initialized from {args.init_from}")
    rng = np.random.default_rng(args.seed+step)
    if rng_state is not None:
        rng.bit_generator.state = rng_state
    torch.manual_seed(args.seed+step)

    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))

    def checkpoint():
        _save(last, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                     "best_val_loss": best, "rng": rng.bit_generator.state, "config": model.config,
                     "args": {k: str(v) for k, v in vars(args).items()}, "torch": torch.__version__})

    log = (args.out/"train-log.jsonl").open("a", encoding="utf-8")
    deadline = time.time()+args.hours*3600
    next_save = time.time()+args.checkpoint_minutes*60
    model.train()
    while step < args.total_steps and time.time() < deadline and not stop["now"]:
        for group in optimizer.param_groups:
            group["lr"] = _lr(step, args)
        feats, mask, toks = _batch(train, rng, args.batch_size, device, args.window_beats)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(feats, mask, toks[:, :-1])
            loss = F.cross_entropy(logits.transpose(1, 2).float(), toks[:, 1:], ignore_index=PAD)
        if not torch.isfinite(loss):
            print("Non-finite loss; stopping without overwriting the last good checkpoint")
            break
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step % 100 == 0:
            log.write(json.dumps({"step": step, "loss": loss.item(), "lr": _lr(step, args), "time": time.time()})+"\n")
            log.flush()
        if len(val) and step % args.eval_every == 0:
            metrics = evaluate(model, val, device, args.eval_batches, args.batch_size, args.seed)
            log.write(json.dumps({"step": step, **metrics})+"\n")
            log.flush()
            if metrics["val_loss"] < best:
                best = metrics["val_loss"]
                _save(args.out/"best.pt", {"model": model.state_dict(), "config": model.config, "step": step, **metrics})
        if time.time() >= next_save:
            checkpoint()
            next_save = time.time()+args.checkpoint_minutes*60
    checkpoint()
    print(f"Stopped at step {step}; checkpoint {last}")


if __name__ == "__main__":
    main()
