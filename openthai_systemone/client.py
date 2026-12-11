"""Local inference: `client.system_one(state, questions[, images])` -> answers, mirroring the TypeSafe SDK."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import torch
from transformers import AutoTokenizer

from .formatting import POINT_BINS_OPTIONS, POINT_BINS_TAG, Encoded, Formatter, bins_decode, collate
from .modeling import OpenThaiSystemOneForDecision, QTYPE_INDEX, confidence_from_probs, use_reference_kernels
from .types import (
    Answer,
    Choice,
    ChoiceAnswer,
    Noul,
    NoulAnswer,
    Point,
    PointAnswer,
    PointCandidate,
    Question,
    Score,
    ScoreAnswer,
    SystemOneResponse,
    Usage,
    parse_question,
)


class SystemOneClient:
    def __init__(
        self,
        model_path: str,
        *,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
        max_total_tokens: int = 65536,
        max_state_tokens: int = 32768,
        model_name: Optional[str] = None,
        max_pixels: Optional[int] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        if dtype is None:  # bf16 on Apple GPUs too: same answers, ~15 % faster
            dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
        self.device = device
        if device != "cuda":
            use_reference_kernels()
        if device == "mps":  # the reference Gated-DeltaNet prefill is ~4x slower on MPS (solve_triangular), see mps_kernels
            from . import mps_kernels
            mps_kernels.install()
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = OpenThaiSystemOneForDecision.from_pretrained(model_path, dtype=dtype).to(device).eval()
        self.vision = bool(self.model.config.is_vision)
        image_processor = None
        if self.vision:
            from transformers import AutoImageProcessor

            try:  # torchvision backend: a few ms per image; the PIL backend costs ~40 ms per image
                image_processor = AutoImageProcessor.from_pretrained(model_path, backend="torchvision")
            except Exception:
                try:
                    image_processor = AutoImageProcessor.from_pretrained(model_path)
                except Exception:  # no torchvision (transformers 5): fast_patchify only needs the settings
                    from .images import processor_settings
                    image_processor = processor_settings(model_path)
        self.fmt = Formatter(self.tok, max_total_tokens=max_total_tokens, max_state_tokens=max_state_tokens,
                             image_processor=image_processor, max_pixels=max_pixels)
        if device == "cuda":
            self.fmt.image_device = device
        if device != "cpu" and torch.get_num_threads() > 8:
            torch.set_num_threads(8)  # batch-1 inference: dozens of CPU threads only add contention on shared hosts
        self.model_name = model_name or "openthai-systemone"  # unchanged for v0.x users; set model_name / OPENTHAI_SYSTEMONE_NAME to override
        pad = self.tok.pad_token_id
        self.pad_id = pad if pad is not None else (self.tok.eos_token_id or 0)

    # ------------------------------------------------------------------ public API
    AUTO_INVARIANT_MIN_OPTIONS = 11  # auto mode: average orders when a choice question has this many options or more
    AUTO_PERMUTATIONS = 8

    @torch.no_grad()
    def system_one(
        self,
        state: Union[str, Dict[str, Any], List[Any]],
        questions: Dict[str, Union[Question, Dict[str, Any]]],
        *,
        permutations: Optional[int] = None,
        images: Optional[Sequence[Any]] = None,
        point_refine: Union[None, bool, Dict[str, Any]] = None,
    ) -> SystemOneResponse:
        """images (vision variant): list of ImageRef / {"id", "data"|"url"|"path"|"image", "role", "detail"}.
        point_refine (vision): True / {"steps": 1, "zoom": 0.5, "adaptive": True} re-points each `point` answer on successively
        zoomed crops around the previous click (large landscape screens: ScreenSpot-Pro 17.7 -> 30.1 with one step)."""
        resp = self.system_one_batch([(state, questions, images)], permutations=permutations)[0]
        if point_refine and images:
            self._refine_points(state, questions, images, resp, point_refine)
        return resp

    # one zoom step: ScreenSpot-v2 82.5 -> 83.5, ScreenSpot-Pro 17.7 -> 30.1 (v1.1, 2 MP); 2-3 steps measured no better
    POINT_REFINE_DEFAULT = {"steps": 1, "zoom": 0.5, "adaptive": True, "cands": 1}  # cands 3: +2 on ScreenSpot-Pro

    def _refine_points(self, state, questions, images, resp, refine) -> None:
        from .images import DEFAULT_MAX_PIXELS, HIGH_DETAIL_MAX_PIXELS, ImageRef, load_image

        cfg = dict(self.POINT_REFINE_DEFAULT, **(refine if isinstance(refine, dict) else {}))
        steps, zoom, adaptive, n_cands = int(cfg["steps"]), float(cfg["zoom"]), bool(cfg["adaptive"]), max(1, int(cfg["cands"]))
        refs = {r.id: r for r in (ImageRef.parse(i) for i in images)}
        for qid, ans in resp.answers.items():
            if getattr(ans, "type", None) != "point" or ans.image not in refs or (ans.abstain or 0) > 0.5:
                continue
            ref = refs[ans.image]
            im = load_image(ref.image)
            W, H = im.size
            budget = HIGH_DETAIL_MAX_PIXELS if ref.detail == "high" else (self.fmt.max_pixels or DEFAULT_MAX_PIXELS)
            if adaptive and (W < H or W * H <= 1.2 * budget):
                continue  # portrait phone shots and screens already at full detail lose context when cropped
            starts = [(c.x, c.y) for c in (ans.candidates or [])[:n_cands]] if n_cands > 1 else []
            best = None
            for sx, sy in starts or [(ans.x, ans.y)]:
                ax, ay, conf, ox, oy, vw, vh = sx * W, sy * H, 0.0, 0.0, 0.0, float(W), float(H)
                for _ in range(steps):
                    cw, ch = vw * zoom, vh * zoom
                    if cw < 200 or ch < 120:
                        break
                    x0 = min(max(ax - cw / 2, ox), ox + vw - cw)
                    y0 = min(max(ay - ch / 2, oy), oy + vh - ch)
                    crop = im.crop((int(x0), int(y0), int(x0 + cw), int(y0 + ch)))
                    r2 = self.system_one_batch([(state, {qid: questions[qid]},
                                                 [{"id": ans.image, "image": crop, "role": ref.role, "detail": ref.detail}])], permutations=1)[0]
                    a2 = r2.answers[qid]
                    ax, ay, conf = x0 + a2.x * crop.size[0], y0 + a2.y * crop.size[1], a2.confidence
                    ox, oy, vw, vh = x0, y0, cw, ch
                if best is None or conf > best[2]:
                    best = (ax, ay, conf)
            ans.x, ans.y = best[0] / W, best[1] / H

    @staticmethod
    def _cyclic_orders(k: int, n: int) -> List[List[int]]:
        """n distinct cyclic shifts of range(k), evenly spread, identity first."""
        n = max(1, min(n, k))
        offsets = sorted({round(j * k / n) % k for j in range(n)})
        return [[(i + off) % k for i in range(k)] for off in offsets]

    @torch.no_grad()
    def _run(self, encs: Sequence[Encoded]):
        batch = collate(encs, self.pad_id)
        batch = {k: (v if k == "image_grid_thw" else v.to(self.device, non_blocking=True)) for k, v in batch.items()}
        batch.pop("labels", None)
        for k in ("point_targets", "point_has_target", "bins_targets", "bins_has_target", "bins_mask"):
            batch.pop(k, None)
        out = self.model(include_abstain=True, **batch)
        pp = out.point_probs.float().cpu() if out.point_probs is not None else None
        return out.probs.float().cpu(), pp

    @torch.no_grad()
    def system_one_batch(
        self,
        items: Sequence[tuple],
        *,
        permutations: Optional[int] = None,
    ) -> List[SystemOneResponse]:
        """items: (state, questions) or (state, questions, images).
        permutations: None = automatic, 1 = single order, n = average over n cyclic option orders per choice question."""
        parsed = []
        for it in items:
            s, qs = it[0], {k: parse_question(v) for k, v in it[1].items()}
            ims = it[2] if len(it) > 2 else None
            parsed.append((s, qs, ims))
        plans = []  # per item: list of option_orders dicts (one per permutation)
        for s, qs, _ in parsed:
            # the options of a coordinate-bin question are positions: their order is never permuted
            choice_k = {qid: len(q.criteria) for qid, q in qs.items()
                        if isinstance(q, Choice) and not q.instructions.lstrip().startswith(POINT_BINS_TAG)}
            n = permutations
            if n is None:
                n = self.AUTO_PERMUTATIONS if any(k >= self.AUTO_INVARIANT_MIN_OPTIONS for k in choice_k.values()) else 1
            n = max(1, min(n, max(choice_k.values(), default=1)))
            orders = {qid: self._cyclic_orders(k, n) for qid, k in choice_k.items()}
            plans.append([{qid: ords[j % len(ords)] for qid, ords in orders.items()} for j in range(n)])
        encs, owner = [], []
        for i, ((s, qs, ims), plan) in enumerate(zip(parsed, plans)):
            proc = None
            for oo in plan:
                e = self.fmt.encode(s, qs, option_orders=oo, images=ims, processed_images=proc)
                if ims and proc is None:  # run the image processor once per item, reuse across permutations
                    from .images import ProcessedImages

                    proc = ProcessedImages(ids=e.image_ids, pixel_values=e.pixel_values, grid_thw=e.image_grid_thw,
                                           sizes=e.image_sizes, n_tokens=[e.n_tokens_of_image(k) for k in range(len(e.image_spans))],
                                           merge=e.merge_size)
                encs.append(e)
                owner.append(i)
        probs, pprobs = self._run(encs)
        # average per item, per question, keyed by option name (order-independent)
        results = []
        for i, (s, qs, _) in enumerate(parsed):
            idx = [j for j, o in enumerate(owner) if o == i]
            base = encs[idx[0]]
            per_q: Dict[str, Dict[str, float]] = {}
            per_q_abstain: Dict[str, float] = {}
            per_q_point: Dict[str, torch.Tensor] = {}
            for j in idx:
                e = encs[j]
                for qi, spec in enumerate(e.specs):
                    if spec.bins:  # a point asked through coordinate bins: keep the raw option probabilities
                        vec = probs[j][qi][:POINT_BINS_OPTIONS] / len(idx)
                        per_q_point[spec.qid] = per_q_point.get(spec.qid, 0) + vec
                        continue
                    if spec.qtype == "point":
                        n = e.n_tokens_of_image(e.point_image_index[qi])
                        p = pprobs[j][qi]
                        vec = torch.cat([p[:n], p[-1:]]) / len(idx)
                        per_q_point[spec.qid] = per_q_point.get(spec.qid, 0) + vec
                        continue
                    p = probs[j][qi]
                    k = len(spec.option_names)
                    pk = p[:k] / p[:k].sum().clamp(min=1e-12)
                    d = per_q.setdefault(spec.qid, {})
                    for name, v in zip(spec.option_names, pk.tolist()):
                        d[name] = d.get(name, 0.0) + v / len(idx)
                    per_q_abstain[spec.qid] = per_q_abstain.get(spec.qid, 0.0) + float(p[self.model.config.abstain_slot]) / len(idx)
            results.append(self._decode_named(base, per_q, per_q_abstain, per_q_point, len(idx)))
        return results

    # ------------------------------------------------------------------ decoding
    def _decode_named(self, enc: Encoded, per_q: Dict[str, Dict[str, float]], abstain: Dict[str, float],
                      per_q_point: Dict[str, torch.Tensor], n_perm: int) -> SystemOneResponse:
        answers: Dict[str, Answer] = {}
        for qi, spec in enumerate(enc.specs):
            if spec.bins:
                d = bins_decode(per_q_point[spec.qid])
                answers[spec.qid] = PointAnswer(
                    x=d["x"], y=d["y"], confidence=d["confidence"], abstain=d["null"], image=enc.image_ids[enc.bins_image_index[qi]],
                    candidates=[PointCandidate(x=d["x"], y=d["y"], p=d["confidence"], bbox=d["bbox"])])
                continue
            if spec.qtype == "point":
                from .images import heatmap_to_candidates

                vec = per_q_point[spec.qid]
                ii = enc.point_image_index[qi]
                hm, wm = enc.merged_grid(ii)
                cands = heatmap_to_candidates(vec[:-1].tolist(), hm, wm)
                null = float(vec[-1])
                if cands:
                    top = cands[0]
                    answers[spec.qid] = PointAnswer(x=top["x"], y=top["y"], confidence=top["p"], abstain=null,
                                                    candidates=[PointCandidate(**c) for c in cands], image=enc.image_ids[ii])
                else:
                    answers[spec.qid] = PointAnswer(x=0.5, y=0.5, confidence=0.0, abstain=null, candidates=[], image=enc.image_ids[ii])
                continue
            d = per_q[spec.qid]
            k = len(spec.option_names)
            # canonical option order = the order the caller gave (identity permutation = enc built from plan[0])
            names = spec.option_names if spec.qtype != "choice" else list(d.keys())
            pk = torch.tensor([d[n] for n in names], dtype=torch.float32)
            pk = pk / pk.sum().clamp(min=1e-12)
            conf = confidence_from_probs(pk, k)
            if spec.qtype == "noul":
                answers[spec.qid] = NoulAnswer(noul=float(d["yes"]))
            elif spec.qtype == "choice":
                prob_map = {n: float(v) for n, v in zip(names, pk.tolist())}
                best = max(prob_map, key=prob_map.get)
                answers[spec.qid] = ChoiceAnswer(choice=best, probabilities=prob_map, confidence=conf, abstain=abstain.get(spec.qid))
            else:  # score: names are "0".."k-1" in level order
                levels = torch.arange(k, dtype=torch.float32)
                score = float((pk * levels).sum())
                answers[spec.qid] = ScoreAnswer(
                    score=score,
                    legend={i: spec.option_descs[i] or str(i) for i in range(k)},
                    probabilities={str(i): float(pk[i]) for i in range(k)},
                    confidence=conf,
                )
        usage = Usage(input_tokens=enc.n_tokens, permutations=n_perm)
        return SystemOneResponse(model=self.model_name, answers=answers, usage=usage)
