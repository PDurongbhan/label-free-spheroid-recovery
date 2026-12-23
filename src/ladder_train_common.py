#!/usr/bin/env python3
r"""
ladder_train_common.py - the single training loop, shared by every model.

One loop for all of them, so that models being compared cannot differ by an unnoticed change in
the training path. The random-number mechanics determine the hashes: the seed is reset per call, the DataLoader uses a
seeded generator, and num_workers is 0 so that augmentation draws from the main torch generator. Changing
any of those changes the initialisation hash and the generator hash, which is what block0_retrain_check
detects.

The target and, through the caller's split, the cell type are parameters; the loop itself is agnostic to
both. saved_rung returns a saved model in place of a training run, and train_rung stops where the
environment variable SPHEROID_NO_TRAINING is set.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import hashlib
import json
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from dataset import augment_pair, set_seed
from measures import load_input
from model import UNet
from ladder_common import build_rung, SIZE


def done(d):
    return (d / "model.pt").exists() and (d / "run_metadata.json").exists()


def saved_rung(cfg, name, records, hp, dev, size=SIZE):
    """(net, init_hash, rng_start) from the model saved under cfg.runs as `name`, or None where there is none.
    Stops if its record gives other training sections or settings than the caller would train with."""
    d = cfg.runs / name
    if not done(d):
        return None
    meta = json.loads((d / "run_metadata.json").read_text())
    asked = {"size": size, "epochs": hp.epochs, "batch": hp.batch, "lr": hp.lr, "base": hp.base, "seed": hp.seed}
    if meta.get("train_ids") != [r["id"] for r in records] or meta.get("hyperparams") != asked:
        raise SystemExit(f"SAVED MODEL DOES NOT MATCH: {d}\n  its record gives other training sections or settings "
                         f"than this run asks for ({asked}); --force trains it again")
    net = UNet(base=hp.base)
    net.load_state_dict(torch.load(d / "model.pt", map_location=dev))
    return net.to(dev).eval(), meta["init_hash"], meta["rng_start_hash"]


class LadderDataset(Dataset):
    """One step's input and the fluorescence target of `target_role`, one pair per section."""
    def __init__(self, cfg, records, quantities, rung, size=SIZE, augment=False, target_role="actin"):
        self.cfg = cfg; self.records = list(records); self.rung = rung; self.size = size
        self.augment = augment; self.target_role = target_role
        self.cache = {r["id"]: build_rung(rung, quantities[r["id"]]).astype("float32") for r in self.records}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        x = torch.from_numpy(self.cache[r["id"]])[None]                       # not min-max scaled, unlike the target
        tg = load_input(self.cfg.canon / r["id"] / f"{r['id']}_{self.target_role}.tif", r["target_channel"], self.size)
        if self.augment:
            x, tg = augment_pair(x, tg)
        return x.float(), tg.float()


def _sd_hash(net):
    h = hashlib.sha256()
    for _, p in sorted(net.state_dict().items()):
        h.update(np.ascontiguousarray(p.detach().cpu().numpy()).tobytes())
    return h.hexdigest()[:16]


def train_rung(cfg, rung, records, quantities, hp, dev, target_role="actin", size=SIZE,
               model_fn=None, log_fn=None, opt_fn=None):
    """Train one step of the input series; returns (net, init_hash, rng_start). Another `model_fn` or
    `opt_fn` draws random numbers differently, so the two hashes will not match the reference ones."""
    if os.environ.get("SPHEROID_NO_TRAINING"):
        raise SystemExit(f"REQUIRED CHECKPOINT MISSING: no saved model for input {rung}, target {target_role}, "
                         f"seed {hp.seed} ({len(records)} training sections)\n  SPHEROID_NO_TRAINING is set, so "
                         "none is trained. Unpack the checkpoint download into runs_dir, or run this script "
                         "by itself to train it.")
    set_seed(hp.seed)
    net = (UNet(base=hp.base) if model_fn is None else model_fn()).to(dev)
    init_hash = _sd_hash(net)
    ds = LadderDataset(cfg, records, quantities, rung, size, augment=True, target_role=target_role)
    gen = torch.Generator().manual_seed(hp.seed)
    dl = DataLoader(ds, batch_size=hp.batch, shuffle=True, generator=gen, num_workers=0)
    opt = (torch.optim.Adam(net.parameters(), lr=hp.lr) if opt_fn is None
           else opt_fn(net.parameters(), hp.lr))
    lossfn = torch.nn.L1Loss()
    rng_start = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:16]
    amp = (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if dev == "cuda" else (lambda: nullcontext())
    for ep in range(1, hp.epochs + 1):
        net.train()
        tot, nb = 0.0, 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with amp():
                loss = lossfn(net(x), y)
            loss.backward(); opt.step()
            if log_fn is not None:
                tot += float(loss.detach()); nb += 1
        if log_fn is not None:
            log_fn(ep, tot / max(nb, 1))
    net.eval()
    return net, init_hash, rng_start


def load_frozen(cfg, prefix, dev, size=SIZE):
    """(net, folder) of the last run by name in cfg.runs that starts with `prefix` and was trained at `size`."""
    for d in sorted(cfg.runs.glob(f"{prefix}*"), reverse=True):
        m = d / "run_metadata.json"
        if m.exists() and (d / "model.pt").exists() and json.loads(m.read_text()).get("hyperparams", {}).get("size") == size:
            base = json.loads(m.read_text()).get("hyperparams", {}).get("base", 32)
            net = UNet(base=base); net.load_state_dict(torch.load(d / "model.pt", map_location=dev)); net.to(dev).eval()
            return net, d
    return None, None
