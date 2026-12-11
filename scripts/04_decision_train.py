"""Stage 2/3: decision-head SFT (and calibration fine-tune) on unified records.

    python scripts/04_decision_train.py --config configs/sft.yaml
    python scripts/04_decision_train.py --config configs/calib.yaml --init runs/sft/latest   # Brier + temperature stage

Reads data/decision/*.train.jsonl + data/synth/*.jsonl, samples sources by weight, applies augmentation
(option shuffling, question shuffling, 3% abstain, state as JSON with random indent), packs by length,
and trains OpenThaiSystemOneForDecision with masked 256-slot cross-entropy.

Vision variant (v1.0): records may carry `images` (paths relative to data/img) and `point` questions; image
processing + tokenisation run in DataLoader workers; the point head is trained with the soft patch-mask loss.

Click through coordinate bins (`extra:` keys, all default off): `point_bins_rate` = probability that a record's point
questions are also asked as `Point(via="bins")` in the same sequence; `point_bins_single_rate` = probability that a record
with point questions becomes ONE such question alone in its sequence (the layout a runtime without the PointHead, e.g.
llama.cpp's /v1/systemone, evaluates); `point_bins_loss_weight` (1.0). The PointHead keeps training on the other records.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openthai_systemone.data.records import Record, read_jsonl  # noqa: E402
from openthai_systemone.formatting import Formatter, bins_hits, collate  # noqa: E402
from openthai_systemone.images import DEFAULT_MAX_PIXELS  # noqa: E402
from openthai_systemone.modeling import OpenThaiSystemOneForDecision, QTYPE_INDEX  # noqa: E402
from openthai_systemone.train_utils import (  # noqa: E402
    Logger, TrainConfig, device_and_dtype, lr_at, make_optimizer, save_checkpoint, set_seed,
)
from openthai_systemone.types import parse_question  # noqa: E402


def load_records(globs: List[str], weights: Dict[str, float], limit_per_source: int = 0) -> Dict[str, List[Record]]:
    by_src: Dict[str, List[Record]] = defaultdict(list)
    for g in globs:
        for f in sorted(glob.glob(g)):
            for r in read_jsonl(f):
                if r.split != "train":
                    continue
                if limit_per_source and len(by_src[r.source]) >= limit_per_source:
                    break
                by_src[r.source].append(r)
    return dict(by_src)


class RecordSampler:
    """Weighted mixture over sources; each source is an epoch-shuffled cycle."""

    def __init__(self, by_src: Dict[str, List[Record]], weights: Dict[str, float], seed: int):
        self.rng = random.Random(seed)
        self.src = list(by_src)
        self.pools = {s: list(v) for s, v in by_src.items()}
        default_w = weights.get("__default__", 1.0)
        # weight ~ user weight * sqrt(size) so big sources don't dominate and small ones aren't starved
        self.w = [weights.get(s, default_w) * math.sqrt(len(self.pools[s])) for s in self.src]
        self.pos = {s: 0 for s in self.src}
        for s in self.src:
            self.rng.shuffle(self.pools[s])

    def next(self) -> Record:
        s = self.rng.choices(self.src, weights=self.w)[0]
        p = self.pools[s]
        if self.pos[s] >= len(p):
            self.rng.shuffle(p)
            self.pos[s] = 0
        r = p[self.pos[s]]
        self.pos[s] += 1
        return r


IMG_ROOT = Path(__file__).resolve().parents[1] / "data/img"


def with_point_bins(qs, labels, rng: random.Random, bins_rate: float, bins_single_rate: float):
    """Coordinate-bin variants of a record's point questions (see the module docstring). Draws from rng only when a rate
    is set, so runs without them encode exactly as before."""
    points = [k for k, q in qs.items() if q.type == "point" and q.via != "bins"]
    if not points or not (bins_rate > 0 or bins_single_rate > 0):
        return qs, labels
    u = rng.random()
    if u < bins_single_rate:
        k = rng.choice(points)
        return {k: qs[k].model_copy(update={"via": "bins"})}, ({k: labels[k]} if k in labels else {})
    if u < bins_single_rate + bins_rate:
        qs, labels = dict(qs), dict(labels)
        for k in points:
            qs[f"{k}__bins"] = qs[k].model_copy(update={"via": "bins"})
            if k in labels:
                labels[f"{k}__bins"] = labels[k]
    return qs, labels


def encode_record(fmt: Formatter, r: Record, rng: random.Random, abstain_rate: float, max_pixels: int = DEFAULT_MAX_PIXELS,
                  bins_rate: float = 0.0, bins_single_rate: float = 0.0):
    qs = {k: parse_question(v) for k, v in r.questions.items()}
    labels = r.labels
    if r.images:
        qs, labels = with_point_bins(qs, labels, rng, bins_rate, bins_single_rate)
    drop = []
    for k, q in qs.items():
        if q.type == "choice" and len(q.criteria) >= 3 and rng.random() < abstain_rate:
            drop.append(k)
    indent = rng.choice([None, None, 1, 2])
    images = None
    if r.images:
        images = [{"id": im["id"], "image": str(IMG_ROOT / im["path"]), "role": im.get("role")} for im in r.images]
        # resolution augmentation: the model must read screens at several scales
        fmt.max_pixels = int(max_pixels * (rng.uniform(0.4, 1.0) if rng.random() < 0.5 else 1.0))
    enc = fmt.encode(r.state, qs, labels=labels, shuffle_options=True, shuffle_questions=True,
                     drop_label_for=drop, rng=rng, state_indent=indent, images=images)
    return enc


class EncodeDataset(torch.utils.data.Dataset):
    """Pre-sampled record sequence -> Encoded, so image decoding/processing runs in DataLoader workers."""

    def __init__(self, records: List[Record], fmt: Formatter, seed: int, abstain_rate: float, max_pixels: int,
                 bins_rate: float = 0.0, bins_single_rate: float = 0.0):
        self.records, self.fmt, self.seed, self.abstain_rate, self.max_pixels = records, fmt, seed, abstain_rate, max_pixels
        self.bins = (bins_rate, bins_single_rate)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1000003 + i)
        try:
            return encode_record(self.fmt, self.records[i], rng, self.abstain_rate, self.max_pixels, *self.bins)
        except Exception as e:  # a broken image must not kill a 12h run; fall back to a text-only neighbour
            print(f"[encode] record {self.records[i].id} failed: {type(e).__name__}: {e}", flush=True)
            for j in range(i + 1, i + 50):
                r = self.records[j % len(self.records)]
                if not r.images:
                    return encode_record(self.fmt, r, rng, self.abstain_rate, self.max_pixels)
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--init", default=None, help="decision checkpoint to continue from (else build from model_path causal LM)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--limit-per-source", type=int, default=0)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    cfg = TrainConfig.load(args.config, resume=args.resume, max_steps=args.max_steps, output_dir=args.output_dir)
    set_seed(cfg.seed)
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.dump(out / "config.yaml")
    device, dtype = device_and_dtype(cfg)
    log = Logger(out)
    ex = cfg.extra

    if args.init or cfg.resume:
        src = cfg.resume or args.init
        tok = AutoTokenizer.from_pretrained(src)
        model = OpenThaiSystemOneForDecision.from_pretrained(src, dtype=dtype if device.type == "cuda" else torch.float32)
    else:
        model, tok = OpenThaiSystemOneForDecision.from_causal_lm(cfg.model_path, torch_dtype=dtype if device.type == "cuda" else torch.float32)
    model.to(device)
    if cfg.gradient_checkpointing:
        model.model.gradient_checkpointing_enable()
    # calibration stage: optionally freeze everything but the head + temperatures
    if ex.get("freeze_backbone"):
        for p in model.model.parameters():
            p.requires_grad_(False)
        if getattr(model, "visual", None) is not None:
            for p in model.visual.parameters():
                p.requires_grad_(False)
    if ex.get("temperatures_only"):  # pure temperature scaling: top answers cannot change
        for n, p in model.named_parameters():
            p.requires_grad_(n == "log_temperature")
    if ex.get("freeze_point_head") and model.point_head is not None:  # calibration: only the point temperature moves
        for n, p in model.point_head.named_parameters():
            p.requires_grad_(n == "log_temperature")
    model.train()
    image_processor = None
    if model.config.is_vision:
        from transformers import AutoImageProcessor

        image_processor = AutoImageProcessor.from_pretrained(cfg.resume or args.init or cfg.model_path)
    max_pixels = int(ex.get("max_pixels", DEFAULT_MAX_PIXELS))
    fmt = Formatter(tok, max_total_tokens=cfg.seq_len, max_state_tokens=min(cfg.seq_len // 2, 32768), image_processor=image_processor, max_pixels=max_pixels)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    by_src = load_records(cfg.data["train_globs"], cfg.data.get("weights", {}), args.limit_per_source)
    n_total = sum(len(v) for v in by_src.values())
    log.log(event="data", sources={k: len(v) for k, v in by_src.items()}, total=n_total)
    sampler = RecordSampler(by_src, cfg.data.get("weights", {}), cfg.seed)
    rng = random.Random(cfg.seed + 1)

    examples_per_step = cfg.micro_batch * cfg.grad_accum
    total_steps = cfg.max_steps or int(cfg.epochs * n_total / examples_per_step)
    opt = make_optimizer(model, cfg)
    step = 0
    if cfg.resume:
        st = torch.load(Path(cfg.resume) / "trainer_state.pt", map_location="cpu")
        opt.load_state_dict(st["optimizer"])
        step = st["step"]
    log.log(event="start", total_steps=total_steps, examples_per_step=examples_per_step, device=str(device))

    abstain_rate = float(ex.get("abstain_rate", 0.03))
    label_smoothing = float(ex.get("label_smoothing", 0.03))
    brier_weight = float(ex.get("brier_weight", 0.0))
    apply_temperature = bool(ex.get("train_temperature", False))
    point_loss_weight = float(ex.get("point_loss_weight", 1.0))
    bins_rate, bins_single_rate = float(ex.get("point_bins_rate", 0.0)), float(ex.get("point_bins_single_rate", 0.0))
    bins_loss_weight = float(ex.get("point_bins_loss_weight", 1.0))

    # pre-sample the record sequence for the remaining steps; workers encode (images + tokens) ahead of the GPU
    n_needed = (total_steps - step) * examples_per_step
    seq = [sampler.next() for _ in range(n_needed)]
    ds = EncodeDataset(seq, fmt, cfg.seed + 1 + step, abstain_rate, max_pixels, bins_rate, bins_single_rate)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.micro_batch, shuffle=False, num_workers=int(ex.get("num_workers", 8)),
                                     collate_fn=lambda encs: (encs, collate(encs, pad_id)), pin_memory=True, persistent_workers=True, prefetch_factor=4)
    it = iter(dl)

    t0 = time.time()
    t_start_step = step
    while step < total_steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total_steps, cfg)
        loss_acc, n_q, n_correct, p_loss_acc, n_p, n_p_hit = 0.0, 0, 0, 0.0, 0, 0
        b_loss_acc, n_b, n_b_hit = 0.0, 0, 0
        for _ in range(cfg.grad_accum):
            encs, batch = next(it)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32):
                o = model(**batch, label_smoothing=label_smoothing, brier_weight=brier_weight,
                          apply_temperature=apply_temperature, point_loss_weight=point_loss_weight,
                          point_bins_loss_weight=bins_loss_weight)
            (o.loss / cfg.grad_accum).backward()
            loss_acc += float(o.loss.detach()) / cfg.grad_accum
            lab = batch["labels"]
            keep = lab != -100
            n_q += int(keep.sum())
            n_correct += int((o.logits.argmax(-1)[keep] == lab[keep]).sum())
            if o.point_loss is not None:
                p_loss_acc += float(o.point_loss.detach()) / cfg.grad_accum
                ht = batch["point_has_target"]
                n_p += int(ht.sum())
                # hit = argmax token lies inside the target support (or null chosen when the target is null)
                n_p_hit += int(((batch["point_targets"].gather(-1, o.point_logits.argmax(-1, keepdim=True)).squeeze(-1) > 0) & ht).sum())
            if o.bins_loss is not None:
                b_loss_acc += float(o.bins_loss.detach()) / cfg.grad_accum
                hits, n = bins_hits(o.logits.detach(), batch["bins_targets"], batch["bins_has_target"])
                n_b_hit += hits
                n_b += n
        gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % cfg.log_every == 0:
            el = time.time() - t0
            done_steps = step - t_start_step
            log.log(step=step, loss=loss_acc, acc=n_correct / max(1, n_q), point_loss=p_loss_acc, point_hit=(n_p_hit / n_p if n_p else None),
                    bins_loss=(b_loss_acc if n_b else None), bins_hit=(n_b_hit / n_b if n_b else None),
                    lr=opt.param_groups[0]["lr"], grad_norm=float(gn),
                    ex_per_s=done_steps * examples_per_step / el, eta_h=(total_steps - step) * el / done_steps / 3600,
                    temps=[round(float(t), 3) for t in model.log_temperature.detach().exp()])
        if step % cfg.save_every == 0 or step == total_steps:
            save_checkpoint(out, model, tok, opt, step, image_processor=image_processor)
    log.log(event="done", steps=step)


if __name__ == "__main__":
    main()
