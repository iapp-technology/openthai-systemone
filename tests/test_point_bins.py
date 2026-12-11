"""Click as a choice over coordinate bins (`Point(via="bins")`): prompt text, soft targets, loss, client decoding and
the trainer's options, on the tiny random vision model of test_vision.py (CPU)."""
import copy
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import pytest
import torch

pytest.importorskip("PIL")
pytest.importorskip("torchvision")

from openthai_systemone.formatting import (
    POINT_BINS, POINT_BINS_NULL_SLOT, POINT_BINS_OPTIONS, Formatter, bin_target, bins_decode, bins_hits, bins_soft_target, collate,
)
from openthai_systemone.types import Choice, Noul, Point, Score, SystemOneRequest

from .test_vision import TOK_PATH, image_processor, make_image, models, tok  # noqa: F401  (fixtures)

ROOT = Path(__file__).resolve().parents[1]
N = POINT_BINS


def shot(im=None, id_="s"):
    return {"id": id_, "image": im if im is not None else make_image(), "role": "screenshot"}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name.split(".")[0].replace("-", "_"), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ prompt text
def test_prompt_text(tok, image_processor):
    fmt = Formatter(tok, image_processor=image_processor)
    e = fmt.encode("screen", {"p": Point(instructions="Save button", via="bins")}, images=[shot()])
    n = e.n_tokens_of_image(0)
    text = tok.decode(e.input_ids)
    assert text == (f"<|ts_img|> [image:s 96x64 screenshot]\n<|vision_start|>{'<|image_pad|>' * n}<|vision_end|>\n"
                    "<|ts_state|> screen\n<|ts_q|><|ts_choice|> [point:xy] Save button\n<|ts_answer|>\n")
    assert e.option_counts == [POINT_BINS_OPTIONS] and e.labels == [-100]
    assert e.point_image_index == [-1] and e.bins_image_index == [0] and e.bins_targets == [None]
    assert e.specs[0].qtype == "choice" and e.specs[0].bins and e.input_ids[e.answer_positions[0]] == fmt.answer_id
    # the raw form (a choice whose instructions carry the tag, what a runtime without a point type is sent) is the same text
    raw = fmt.encode("screen", {"p": Choice(instructions="[point:xy] Save button", criteria={str(i): None for i in range(2 * N)})},
                     images=[shot()], shuffle_options=True, rng=random.Random(1))
    assert raw.input_ids == e.input_ids and raw.option_counts == [2 * N] and not raw.specs[0].bins
    assert raw.specs[0].option_names == [str(i) for i in range(2 * N)]  # never shuffled: the options are positions
    # several images: the question names its image
    two = fmt.encode("screen", {"p": Point(instructions="thing", image="b", via="bins")}, images=[shot(id_="a"), shot(make_image(64, 64), "b")])
    assert "<|ts_q|><|ts_choice|> [point:xy] [image:b] thing\n<|ts_answer|>" in tok.decode(two.input_ids) and two.bins_image_index == [1]
    with pytest.raises(ValueError):
        fmt.encode("screen", {"p": Point(instructions="x", via="bins")})  # a click needs an image


def test_prompt_text_equals_llama_template(tok, image_processor):
    """The same request rendered by the `systemone` template of the llama.cpp export gives the same text."""
    jinja2 = pytest.importorskip("jinja2")
    try:
        export = load_script("48_llamacpp_vision_export.py")
    except Exception as e:  # the export script is optional tooling
        pytest.skip(f"export script unavailable: {e}")
    fmt = Formatter(tok, image_processor=image_processor)
    e = fmt.encode("os: windows\ngoal: save", {"p": Point(instructions="ปุ่มบันทึก", via="bins")}, images=[shot()])
    n = e.n_tokens_of_image(0)
    ours = tok.decode(e.input_ids).replace(f"<|vision_start|>{'<|image_pad|>' * n}<|vision_end|>", "<IMG>")
    rendered = jinja2.Environment().from_string(export.systemone_template()).render(
        state={"images": ["s 96x64 screenshot"], "state": "os: windows\ngoal: save"}, instructions="[point:xy] ปุ่มบันทึก", type="choice",
        options=[{"key": str(i), "description": None, "label": "A"} for i in range(POINT_BINS_OPTIONS)], images=["<IMG>"])
    assert ours == rendered + "\n"  # ours ends the answer line; the answer token is the last one read either way


# ------------------------------------------------------------------ targets and decoding
def test_soft_targets():
    t = bins_soft_target([0.5, 0.25, 0.83, 0.62])
    x, y = t[:N], t[N:2 * N]
    assert t.shape == (POINT_BINS_OPTIONS,) and abs(float(x.sum()) - 1) < 1e-6 and abs(float(y.sum()) - 1) < 1e-6
    assert float(t[POINT_BINS_NULL_SLOT]) == 0
    nz = x.nonzero().flatten().tolist()
    assert nz[0] == int(0.5 * N) and nz[-1] == int(0.83 * N) and nz == list(range(nz[0], nz[-1] + 1))
    assert float(x[70]) == pytest.approx(float(x[80])) and float(x[nz[0]]) < float(x[70])  # the edge bin is half covered
    null = bins_soft_target(None)
    assert float(null[POINT_BINS_NULL_SLOT]) == 1 and float(null.sum()) == 1
    pt = bins_soft_target([0.2, 0.9, 0.2, 0.9])  # a click point: one bin per axis
    assert pt[:N].argmax().item() == int(0.2 * N) and pt[N:2 * N].argmax().item() == int(0.9 * N) and float(pt.max()) == 1
    edge = bins_soft_target([0.99, 0.0, 1.0, 0.004])
    assert edge[:N].argmax().item() == N - 1 and edge[N:2 * N].argmax().item() == 0

    def reference(lo, hi, n):  # the probe's definition (scripts/49_point_bins_probe.py)
        r = torch.zeros(n)
        lo, hi = max(0.0, min(lo, hi)), min(1.0, max(lo, hi))
        for i in range(n):
            o = min(hi, (i + 1) / n) - max(lo, i / n)
            if o > 0:
                r[i] = o
        if r.sum() <= 0:
            r[min(n - 1, int((lo + hi) / 2 * n))] = 1.0
        return r / r.sum()
    rng = random.Random(0)
    for _ in range(200):
        a, b = rng.random(), rng.random()
        assert torch.allclose(bin_target(a, b), reference(a, b, N), atol=1e-6)


def test_decode():
    d = bins_decode(bins_soft_target([0.5, 0.25, 0.83, 0.62]))
    assert abs(d["x"] - 0.665) < 0.01 and abs(d["y"] - 0.435) < 0.01  # the centre of the box, not an arbitrary bin of it
    assert d["p_x"] > 0.99 and d["p_y"] > 0.99 and d["null"] == 0 and d["confidence"] == pytest.approx(d["p_x"] * d["p_y"])
    assert d["bbox"][0] <= 0.5 <= d["bbox"][2] and abs(d["bbox"][2] - 0.83) < 0.01
    # mass on the null slot is reported as the null probability, whatever the scale of the input
    p = torch.cat([torch.full((N,), 0.1 / N), torch.full((N,), 0.1 / N), torch.tensor([0.8])]) * 7
    assert bins_decode(p)["null"] == pytest.approx(0.8, abs=1e-5)
    # two peaks on one axis: the click follows the higher one and its confidence is that peak's share
    q = torch.zeros(POINT_BINS_OPTIONS)
    q[10], q[100], q[N + 50] = 0.6, 0.4, 1.0
    d = bins_decode(q)
    assert abs(d["x"] - 10.5 / N) < 1e-6 and d["p_x"] == pytest.approx(0.6) and d["p_y"] == pytest.approx(1.0)
    assert bins_decode(q[: 2 * N])["null"] == 0.0  # the form without the null option


def test_request_accepts_via():
    req = SystemOneRequest(state="s", images=[{"id": "s", "data": "x"}], questions={"p": {"type": "point", "instructions": "x", "via": "bins"}})
    assert req.questions["p"].via == "bins" and Point(instructions="x").via is None
    with pytest.raises(Exception):
        SystemOneRequest(state="s", images=[{"id": "s", "data": "x"}], questions={"p": {"type": "point", "instructions": "x", "via": "grid"}})


# ------------------------------------------------------------------ records without bins are untouched
# (text, vision) fingerprints computed with the code before the bins change. The base repo's Thai tokens depend on the
# tokenizer class transformers picks for it: Qwen2Tokenizer up to 5.17, Qwen3_5Tokenizer in later versions.
GOLDEN = {
    "Qwen2Tokenizer": ("3ceeb19dee8374ec5bc5c9b8ffbcd95c9d6ca0a0", "677c142d28b7ec4774df193cb96bffb4f008e79d"),
    "Qwen3_5Tokenizer": ("4134efa48832fc57c9672c40b83b36a2816e651a", "aded196fe7ff369a57af2b6777cc8ed6ac3c5ef2"),
}


def fingerprint(e, batch):
    blob = json.dumps([e.input_ids, e.answer_positions, e.option_counts, e.labels, e.point_image_index, sorted(batch)])
    return hashlib.sha1(blob.encode()).hexdigest()


def test_records_without_bins_encode_as_before():
    from transformers import AutoImageProcessor, AutoTokenizer

    try:
        t1, t2, ip = AutoTokenizer.from_pretrained(TOK_PATH), AutoTokenizer.from_pretrained(TOK_PATH), AutoImageProcessor.from_pretrained(TOK_PATH)
    except Exception as e:  # offline
        pytest.skip(f"tokenizer unavailable: {e}")
    if type(t1).__name__ not in GOLDEN:
        pytest.skip(f"no fingerprint for {type(t1).__name__}")
    golden_text, golden_vision = GOLDEN[type(t1).__name__]
    e = Formatter(t1).encode(
        {"ticket": "ลูกค้าแจ้งว่าเข้าระบบไม่ได้", "n": 3},
        {"cat": Choice(instructions="หมวดใด", criteria={"billing": "เรื่องเงิน", "login": None, "other": None}),
         "urgent": Noul(instructions="ด่วนไหม"), "sev": Score(instructions="severity", criteria=["low", "mid", "high"])},
        labels={"cat": "login", "urgent": True, "sev": 2})
    batch = collate([e], 0)
    assert fingerprint(e, batch) == golden_text and not any(k.startswith("bins") for k in batch)
    v = Formatter(t2, image_processor=ip).encode(
        "goal: press <image:s> now",
        {"where": Point(instructions="ปุ่มสีเหลือง", image="s"),
         "op": Choice(instructions="next op", criteria={"CLICK": None, "TYPE": "type text", "DONE": None}), "ok": Noul(instructions="loaded?")},
        images=[shot()], labels={"where": {"bbox": [0.5, 0.25, 0.83, 0.62]}, "op": "CLICK", "ok": False})
    batch = collate([v], 0)
    assert fingerprint(v, batch) == golden_vision and not any(k.startswith("bins") for k in batch)
    assert v.bins_image_index == [-1, -1, -1] and v.bins_targets == [None, None, None]


# ------------------------------------------------------------------ loss, training, client
BOXES = [(0.10, 0.10, 0.13, 0.14), (0.60, 0.50, 0.63, 0.55), (0.40, 0.05, 0.55, 0.30), None]  # None = not on the image


def samples():
    return [(make_image(96, 64, box or (0.0, 0.0, 0.02, 0.02)), f"target number {i}", box) for i, box in enumerate(BOXES)]


def bins_batch(fmt, pad):
    encs = [fmt.encode("screen", {"p": Point(instructions=ins, via="bins")}, images=[shot(im)], labels={"p": {"bbox": list(box) if box else None}})
            for im, ins, box in samples()]
    return collate(encs, pad)


def test_overfit_then_client_clicks_inside(models, image_processor, tmp_path):
    _, vis_model, vtok, _, _ = models
    torch.manual_seed(0)
    model = copy.deepcopy(vis_model).train()
    fmt = Formatter(vtok, image_processor=image_processor)
    batch = bins_batch(fmt, vtok.pad_token_id or 0)
    assert {"bins_targets", "bins_has_target", "bins_mask"} <= set(batch) and batch["bins_has_target"].all() and batch["bins_mask"].all()
    assert batch["bins_targets"].shape == (4, 1, POINT_BINS_OPTIONS) and float(batch["bins_targets"][3, 0, POINT_BINS_NULL_SLOT]) == 1
    tgt = batch["bins_targets"][:3, 0]
    floor = float(-(tgt * tgt.clamp(min=1e-12).log()).sum(-1).sum() / 4)  # the soft targets' own entropy: the loss cannot go below
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    losses = []
    for _ in range(80):
        out = model(**batch)
        assert out.bins_loss is not None and out.point_loss is None and torch.isfinite(out.loss)
        opt.zero_grad()
        out.loss.backward()
        opt.step()
        losses.append(float(out.bins_loss.detach()))
    assert losses[0] > 2 * torch.log(torch.tensor(float(N))).item() * 0.6  # starts near 2 ln(127): nothing is known yet
    assert losses[-1] - floor < 0.15 * (losses[0] - floor), (losses[0], losses[-1], floor)
    model.eval()
    hits, n = bins_hits(model(**batch).logits, batch["bins_targets"], batch["bins_has_target"])
    assert (hits, n) == (4, 4)

    from openthai_systemone.client import SystemOneClient
    from openthai_systemone.types import PointAnswer

    model.save_pretrained(tmp_path)
    vtok.save_pretrained(tmp_path)
    image_processor.save_pretrained(tmp_path)
    c = SystemOneClient(str(tmp_path), device="cpu")
    for im, ins, box in samples():
        r = c.system_one("screen", {"p": {"type": "point", "instructions": ins, "via": "bins"}}, images=[shot(im)])
        a = r.answers["p"]
        assert isinstance(a, PointAnswer) and a.image == "s" and r.usage.permutations == 1
        if box is None:
            assert a.abstain > 0.5
            continue
        assert a.abstain < 0.5 and box[0] <= a.x <= box[2] and box[1] <= a.y <= box[3], (box, a.x, a.y)
        assert 0 < a.confidence <= 1 and len(a.candidates) == 1 and a.candidates[0].bbox[0] <= a.x <= a.candidates[0].bbox[2]
        # the raw choice form returns the option probabilities a runtime without a point type reports; same click
        raw = c.system_one("screen", {"p": {"type": "choice", "instructions": f"[point:xy] {ins}",
                                           "criteria": {str(i): None for i in range(POINT_BINS_OPTIONS)}}}, images=[shot(im)])
        assert raw.usage.permutations == 1 and raw.answers["p"].type == "choice"
        d = bins_decode([raw.answers["p"].probabilities[str(i)] for i in range(POINT_BINS_OPTIONS)])
        assert abs(d["x"] - a.x) < 1e-4 and abs(d["y"] - a.y) < 1e-4 and abs(d["null"] - a.abstain) < 1e-4
    # zoom refinement works on bins answers too (small screen: adaptive mode leaves it alone)
    r = c.system_one("screen", {"p": {"type": "point", "instructions": "target number 0", "via": "bins"}}, images=[shot(samples()[0][0])],
                     point_refine=True)
    assert r.answers["p"].type == "point"


def test_bins_and_point_head_train_together(models, image_processor):
    _, vis_model, vtok, _, _ = models
    model = copy.deepcopy(vis_model).train()
    fmt = Formatter(vtok, image_processor=image_processor)
    box = [0.5, 0.25, 0.83, 0.62]
    qs = {"where": Point(instructions="yellow box", image="a"), "where_b": Point(instructions="yellow box", image="a", via="bins"),
          "gone_b": Point(instructions="red box", image="b", via="bins"), "ok": Noul(instructions="loaded?")}
    e1 = fmt.encode("two images", qs, images=[shot(id_="a"), shot(make_image(64, 64), "b")],
                    labels={"where": box, "where_b": box, "gone_b": {"bbox": None}, "ok": False})
    e2 = fmt.encode("one image", {"w": Point(instructions="box")}, images=[shot(make_image(128, 64), "x")], labels={"w": [0.1, 0.1, 0.2, 0.2]})
    assert "[point:xy] [image:a] yellow box" in vtok.decode(e1.input_ids) and "[point:xy] [image:b] red box" in vtok.decode(e1.input_ids)
    assert e1.point_image_index == [0, -1, -1, -1] and e1.bins_image_index == [-1, 0, 1, -1] and e1.labels == [-100, -100, -100, 0]
    batch = collate([e1, e2], vtok.pad_token_id or 0)
    assert batch["bins_has_target"].tolist() == [[False, True, True, False], [False, False, False, False]]
    out = model(**batch)
    assert out.point_loss is not None and out.bins_loss is not None and out.slot_loss is not None
    assert float(out.loss) == pytest.approx(float(out.slot_loss + out.point_loss + out.bins_loss), rel=1e-5)
    assert torch.isinf(out.point_logits[0, 1]).all() and torch.isfinite(out.point_logits[0, 0]).any()  # no PointHead row for bins
    assert torch.isfinite(out.logits[0, 1, :POINT_BINS_OPTIONS]).all()
    out.loss.backward()
    assert model.point_head.null_key.grad is not None and float(model.point_head.null_key.grad.abs().sum()) > 0
    g = model.slot_head.weight.grad
    assert float(g[:N].abs().sum()) > 0 and float(g[N:2 * N].abs().sum()) > 0 and float(g[POINT_BINS_NULL_SLOT].abs().sum()) > 0
    model.zero_grad()
    # the weight scales only the bins term; the reference value matches the definition
    half = model(**batch, point_bins_loss_weight=0.5)
    assert float(half.loss) == pytest.approx(float(half.slot_loss + half.point_loss + 0.5 * half.bins_loss), rel=1e-5)
    lg = out.logits[0, 1, :POINT_BINS_OPTIONS].detach()
    t = batch["bins_targets"][0, 1]
    on = (-(t[:N] * lg[:N].log_softmax(-1)).sum() - (t[N:2 * N] * lg[N:2 * N].log_softmax(-1)).sum()
          - torch.log1p(-lg.softmax(-1)[POINT_BINS_NULL_SLOT]))
    null = -out.logits[0, 2, :POINT_BINS_OPTIONS].detach().log_softmax(-1)[POINT_BINS_NULL_SLOT]
    assert float(out.bins_loss) == pytest.approx(float((on + null) / 2), rel=1e-4)


# ------------------------------------------------------------------ trainer options
def test_trainer_bins_options(tok, image_processor, tmp_path, monkeypatch):
    from openthai_systemone.data.records import Record

    train = load_script("04_decision_train.py")
    make_image().save(tmp_path / "a.png")
    monkeypatch.setattr(train, "IMG_ROOT", tmp_path)
    fmt = Formatter(tok, image_processor=image_processor)
    r = Record(id="x", source="t", lang="en", state="screen",
               questions={"w0": {"type": "point", "instructions": "box", "image": "s"}, "w1": {"type": "point", "instructions": "gone", "image": "s"},
                          "ok": {"type": "noul", "instructions": "loaded?"}},
               labels={"w0": {"bbox": [0.5, 0.25, 0.83, 0.62]}, "w1": {"bbox": None}, "ok": True},
               images=[{"id": "s", "path": "a.png", "role": "screenshot"}])
    base = train.encode_record(fmt, r, random.Random(5), 0.0)
    off = train.encode_record(fmt, r, random.Random(5), 0.0, bins_rate=0.0, bins_single_rate=0.0)
    assert base.input_ids == off.input_ids and not any(s.bins for s in off.specs)  # rates off: same encoding, same rng stream
    single = train.encode_record(fmt, r, random.Random(5), 0.0, bins_rate=0.0, bins_single_rate=1.0)
    assert len(single.specs) == 1 and single.specs[0].bins and single.bins_targets[0] is not None and single.point_image_index == [-1]
    assert tok.decode(single.input_ids).count("<|ts_q|>") == 1 and "<|ts_point|>" not in tok.decode(single.input_ids)
    both = train.encode_record(fmt, r, random.Random(5), 0.0, bins_rate=1.0, bins_single_rate=0.0)
    assert sorted(s.qid for s in both.specs) == ["ok", "w0", "w0__bins", "w1", "w1__bins"]
    by = {s.qid: i for i, s in enumerate(both.specs)}
    assert float(both.bins_targets[by["w1__bins"]][POINT_BINS_NULL_SLOT]) == 1 and both.point_targets[by["w1"]] is not None
    assert abs(float(both.bins_targets[by["w0__bins"]][:N].sum()) - 1) < 1e-6 and both.bins_targets[by["w0"]] is None
    # a text record never gets one
    t = Record(id="y", source="t", lang="en", state="hello", questions={"ok": {"type": "noul", "instructions": "greeting?"}}, labels={"ok": True})
    a = train.encode_record(fmt, t, random.Random(5), 0.0)
    b = train.encode_record(fmt, t, random.Random(5), 0.0, bins_rate=1.0, bins_single_rate=0.0)
    assert a.input_ids == b.input_ids


def test_server_round_trip(models, image_processor, tmp_path):
    _, vis_model, vtok, _, _ = models
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from openthai_systemone import server
    import base64
    import io
    import os

    vis_model.save_pretrained(tmp_path)
    vtok.save_pretrained(tmp_path)
    image_processor.save_pretrained(tmp_path)
    os.environ["OPENTHAI_SYSTEMONE_MODEL"] = str(tmp_path)
    server.get_client.cache_clear()
    buf = io.BytesIO()
    make_image().save(buf, format="PNG")
    data = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    images = [{"id": "s", "data": data, "role": "screenshot"}]
    body = {"state": "screen", "images": images,
            "questions": {"bins": {"type": "point", "instructions": "yellow", "image": "s", "via": "bins"},
                          "head": {"type": "point", "instructions": "yellow", "image": "s"}}}
    raw = {"state": "screen", "images": images,  # the same first question in its raw choice form, as its own request
           "questions": {"raw": {"type": "choice", "instructions": "[point:xy] yellow", "criteria": {str(i): None for i in range(POINT_BINS_OPTIONS)}}}}
    try:
        with TestClient(server.app) as tc:
            r = tc.post("/v1/systemone", json=body)
            assert r.status_code == 200, r.text
            a = r.json()["answers"]
            assert a["bins"]["type"] == "point" and 0 <= a["bins"]["x"] <= 1 and 0 <= a["bins"]["abstain"] <= 1 and a["bins"]["image"] == "s"
            assert a["head"]["type"] == "point"
            r = tc.post("/v1/systemone", json=raw)
            assert r.status_code == 200, r.text
            c = r.json()["answers"]["raw"]
            assert c["type"] == "choice" and len(c["probabilities"]) == POINT_BINS_OPTIONS
            # "bins" is the first question of its request, so its prompt up to the answer token is the raw request's prompt
            d = bins_decode([c["probabilities"][str(i)] for i in range(POINT_BINS_OPTIONS)])
            assert abs(d["x"] - a["bins"]["x"]) < 1e-4 and abs(d["y"] - a["bins"]["y"]) < 1e-4
    finally:
        server.get_client.cache_clear()
        os.environ.pop("OPENTHAI_SYSTEMONE_MODEL")
