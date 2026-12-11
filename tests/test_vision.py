"""Vision variant tests on tiny random configs (CPU): formatting with images, point targets, PointHead forward/backward,
text-only equivalence with the source text model, client + server round trip."""
import json
import math

import pytest
import torch

pytest.importorskip("PIL")
pytest.importorskip("torchvision")

from PIL import Image
from transformers import AutoConfig, AutoTokenizer

from openthai_systemone.configuration import OpenThaiSystemOneConfig
from openthai_systemone.formatting import Formatter, TOK_POINT, TOK_IMG, collate
from openthai_systemone.images import ImageRef, bbox_to_token_target, heatmap_to_candidates, token_xy
from openthai_systemone.modeling import OpenThaiSystemOneForDecision, use_reference_kernels
from openthai_systemone.types import Choice, Noul, Point, SystemOneRequest

use_reference_kernels()

TOK_PATH = "Qwen/Qwen3.5-0.8B-Base"


def text_cfg(vocab):
    return AutoConfig.for_model(
        "qwen3_5_text", hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        vocab_size=vocab, layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        max_position_embeddings=2048, tie_word_embeddings=False,
    )


def vision_cfg():
    return AutoConfig.for_model(
        "qwen3_5_vision", depth=2, hidden_size=32, intermediate_size=64, num_heads=2, patch_size=16, spatial_merge_size=2,
        temporal_patch_size=2, out_hidden_size=64, num_position_embeddings=16, in_channels=3, deepstack_visual_indexes=[],
    )


@pytest.fixture(scope="module")
def tok():
    try:
        t = AutoTokenizer.from_pretrained(TOK_PATH)
    except Exception as e:  # offline
        pytest.skip(f"tokenizer unavailable: {e}")
    return t


@pytest.fixture(scope="module")
def image_processor():
    from transformers import AutoImageProcessor

    try:
        return AutoImageProcessor.from_pretrained(TOK_PATH)
    except Exception as e:
        pytest.skip(f"image processor unavailable: {e}")


@pytest.fixture(scope="module")
def models(tmp_path_factory, tok):
    """text-only tiny model saved to disk + a tiny multimodal source checkpoint -> vision model built from both."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    from openthai_systemone.formatting import add_special_tokens, TOK_ANSWER

    torch.manual_seed(0)
    t = tok
    add_special_tokens(t)  # v0.x tokens only
    tdir = tmp_path_factory.mktemp("text")
    tc = text_cfg(len(t) + 2)  # room for the 2 vision control tokens later; text model uses len(t)
    tc.vocab_size = len(t)
    cfg = OpenThaiSystemOneConfig(text_config=tc, answer_token_id=t.convert_tokens_to_ids(TOK_ANSWER), pad_token_id=t.pad_token_id)
    text_model = OpenThaiSystemOneForDecision(cfg).float().eval()
    text_model.save_pretrained(tdir)
    t.save_pretrained(tdir)
    # multimodal source with the same text config shape (weights random; only the visual.* part is used)
    vdir = tmp_path_factory.mktemp("vsrc")
    mm = Qwen3_5Config(text_config=text_cfg(len(t)), vision_config=vision_cfg(),
                       image_token_id=t.convert_tokens_to_ids("<|image_pad|>"),
                       vision_start_token_id=t.convert_tokens_to_ids("<|vision_start|>"),
                       vision_end_token_id=t.convert_tokens_to_ids("<|vision_end|>"))
    src = Qwen3_5ForConditionalGeneration(mm).float()
    src.save_pretrained(vdir, safe_serialization=True)
    vis_model, vtok = OpenThaiSystemOneForDecision.from_text_decision_model(str(tdir), str(vdir), torch_dtype=torch.float32)
    vis_model = vis_model.eval()
    return text_model, vis_model, vtok, tdir, vdir


def make_image(w=96, h=64, box=(0.5, 0.25, 0.83, 0.62)):
    im = Image.new("RGB", (w, h), (30, 30, 30))
    for x in range(int(box[0] * w), int(box[2] * w)):
        for y in range(int(box[1] * h), int(box[3] * h)):
            im.putpixel((x, y), (255, 200, 0))
    return im


# ------------------------------------------------------------------ geometry helpers
def test_bbox_target_odd_sizes():
    t = bbox_to_token_target([0.0, 0.0, 0.5, 0.5], 3, 5)
    assert t.shape == (16,) and abs(t.sum() - 1) < 1e-6 and t[-1] == 0
    # top-left cell fully covered, cell (row 1, col 2) partially
    assert t[0] > t[1 * 5 + 2] > 0
    n = bbox_to_token_target(None, 3, 5)
    assert n[-1] == 1.0
    pt = bbox_to_token_target([0.9, 0.9, 0.9, 0.9], 3, 5)
    assert pt.argmax().item() == 2 * 5 + 4


def test_heatmap_candidates():
    hm, wm = 4, 6
    p = [0.0] * (hm * wm)
    p[1 * wm + 2] = 0.4
    p[1 * wm + 3] = 0.3  # neighbour -> same cluster
    p[3 * wm + 5] = 0.2  # far -> second cluster
    c = heatmap_to_candidates(p, hm, wm)
    assert len(c) == 2 and abs(c[0]["p"] - 0.7) < 1e-6
    x, y = token_xy(1 * wm + 2, hm, wm)
    assert abs(c[0]["x"] - (0.4 * x + 0.3 * token_xy(1 * wm + 3, hm, wm)[0]) / 0.7) < 1e-4 and abs(c[0]["y"] - y) < 1e-6


def test_fast_patchify_matches_hf_processor(image_processor):
    from openthai_systemone.images import process_images

    for size in ((320, 240), (1280, 800), (97, 61)):
        im = make_image(*size)
        ref = process_images(image_processor, [ImageRef(id="a", image=im)], fast=False)
        ours = process_images(image_processor, [ImageRef(id="a", image=im)], fast=True)
        assert ref.grid_thw == ours.grid_thw, (size, ref.grid_thw, ours.grid_thw)
        assert ref.pixel_values.shape == ours.pixel_values.shape
        assert torch.allclose(ref.pixel_values.float(), ours.pixel_values.float(), atol=2e-2), (size, (ref.pixel_values.float() - ours.pixel_values.float()).abs().max())


# ------------------------------------------------------------------ formatting
def test_encode_with_images_and_point(tok, image_processor):
    fmt = Formatter(tok, image_processor=image_processor)
    qs = {"where": Point(instructions="ปุ่มสีเหลือง", image="screen"), "ok": Noul(instructions="is it loaded?"),
          "which": Choice(instructions="pick", criteria={"a": None, "b": None})}
    im = make_image()
    e = fmt.encode("state <image:screen> tail", qs, images=[{"id": "screen", "image": im, "role": "screenshot"}],
                   labels={"where": {"bbox": [0.5, 0.25, 0.83, 0.62]}, "ok": True, "which": "b"})
    assert e.image_ids == ["screen"] and len(e.image_spans) == 1
    s0, e0 = e.image_spans[0]
    n = e.n_tokens_of_image(0)
    assert n == e.image_grid_thw[0][0] * e.image_grid_thw[0][1] * e.image_grid_thw[0][2] // 4
    assert all(i == fmt.image_pad_id for i in e.input_ids[s0:e0])
    assert e.input_ids[s0 - 1] == fmt.vision_start_id and e.input_ids[e0] == fmt.vision_end_id
    # inline placement: state token comes before the image block, "tail" after
    assert e.input_ids.index(fmt.state_id) < s0
    assert e.point_image_index == [0, -1, -1] and e.option_counts == [0, 2, 2]
    assert e.point_targets[0] is not None and e.point_targets[0].shape[0] == n + 1 and e.point_targets[1] is None
    assert e.labels == [-100, 1, 1]
    hm, wm = e.merged_grid(0)
    assert e.point_targets[0][: hm * wm].argmax().item() >= 0
    txt = tok.decode(e.input_ids[e.input_ids.index(fmt.point_id) : e.answer_positions[0] + 1])
    assert txt.startswith(TOK_POINT) and "[image:screen]" in txt and "ปุ่มสีเหลือง" in txt
    # collate carries the vision tensors
    batch = collate([e, fmt.encode("plain", {"ok": Noul(instructions="x")})], tok.pad_token_id or 0)
    assert batch["pixel_values"].shape[0] == e.pixel_values.shape[0]
    assert batch["mm_token_type_ids"][0, s0:e0].all() and batch["mm_token_type_ids"][1].sum() == 0
    assert batch["point_image_index"].tolist() == [[0, -1, -1], [-1, -1, -1]]
    assert batch["point_has_target"][0, 0] and batch["qtypes"][0].tolist() == [3, 2, 0]


def test_text_only_formatter_rejects_images(tok):
    fmt = Formatter(tok)
    with pytest.raises(ValueError):
        fmt.encode("s", {"w": Point(instructions="x")}, images=[{"id": "a", "image": make_image()}])


def test_position_ids_match_reference(models, image_processor):
    """collate()'s vectorised 3-D position ids == transformers' get_rope_index (padded batch, 1 and 2 images, inline image)."""
    from openthai_systemone.formatting import mrope_position_ids

    _, vis_model, vtok, _, _ = models
    fmt = Formatter(vtok, image_processor=image_processor)
    e1 = fmt.encode("a <image:a> b", {"w": Point(instructions="x", image="a"), "n": Noul(instructions="y")}, images=[{"id": "a", "image": make_image(96, 64)}])
    e2 = fmt.encode("two", {"w": Point(instructions="x", image="b")}, images=[{"id": "a", "image": make_image(64, 64)}, {"id": "b", "image": make_image(128, 96)}])
    batch = collate([e1, e2], vtok.pad_token_id or 0)
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    from openthai_systemone.modeling import mrope_positions_from_ids

    qref = Qwen3_5Model(Qwen3_5Config(text_config=text_cfg(len(vtok)), vision_config=vision_cfg(), image_token_id=vis_model.config.image_token_id))
    ref, _ = qref.get_rope_index(batch["input_ids"], batch["mm_token_type_ids"], image_grid_thw=batch["image_grid_thw"], attention_mask=batch["attention_mask"])
    from_ids = mrope_positions_from_ids(batch["input_ids"], batch["attention_mask"], batch["image_grid_thw"], vis_model.config.image_token_id, 2)
    ours = batch["position_ids"]
    valid = batch["attention_mask"].bool()
    assert torch.equal(ref[:, valid], ours[:, valid]), (ref[:, 0, :20], ours[:, 0, :20])
    assert torch.equal(ref[:, valid], from_ids[:, valid])
    # and the forward with our ids equals the forward that computes them internally
    dev = {k: v for k, v in batch.items() if k not in ("labels", "point_targets", "point_has_target")}
    with torch.no_grad():
        a = vis_model(**dev).probs
        dev2 = dict(dev); dev2.pop("position_ids")
        b = vis_model(**dev2).probs
    assert torch.allclose(a, b, atol=1e-5)


# ------------------------------------------------------------------ model
def test_text_only_forward_matches_source(models, tok):
    text_model, vis_model, vtok, _, _ = models
    fmt = Formatter(tok)
    e = fmt.encode("ticket: แอปล่ม", {"d": Choice(instructions="dept", criteria={"billing": None, "technical": None}), "u": Noul(instructions="urgent?")})
    batch = collate([e], tok.pad_token_id or 0)
    batch.pop("labels")
    with torch.no_grad():
        a = text_model(**batch).probs
        b = vis_model(**batch).probs
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()
    # slot head / temperatures copied, 4th temperature added
    assert vis_model.log_temperature.numel() == 3 and torch.equal(vis_model.slot_head.weight, text_model.slot_head.weight)


def test_vision_forward_point_loss_backward(models, image_processor):
    _, vis_model, vtok, _, _ = models
    fmt = Formatter(vtok, image_processor=image_processor)
    qs = {"where": Point(instructions="yellow box", image="a"), "other": Point(instructions="nothing", image="b"),
          "ok": Noul(instructions="loaded?")}
    e1 = fmt.encode("two images", qs, images=[{"id": "a", "image": make_image()}, {"id": "b", "image": make_image(64, 64)}],
                    labels={"where": [0.5, 0.25, 0.83, 0.62], "other": {"bbox": None}, "ok": False})
    e2 = fmt.encode("one image", {"where": Point(instructions="box")}, images=[{"id": "x", "image": make_image(128, 64)}],
                    labels={"where": [0.1, 0.1, 0.2, 0.2]})
    batch = collate([e1, e2], vtok.pad_token_id or 0)
    out = vis_model(**batch)
    assert out.point_logits.shape[:2] == (2, 3)
    L = batch["point_targets"].shape[-1]
    assert out.point_logits.shape[-1] == L
    n0 = e1.n_tokens_of_image(0)
    pl = out.point_logits[0, 0]
    assert torch.isfinite(pl[:n0]).all() and torch.isfinite(pl[-1]) and torch.isinf(pl[n0:-1]).all()
    assert torch.isinf(out.point_logits[0, 2]).all()  # noul question has no point row
    assert abs(out.point_probs[0, 0].sum().item() - 1) < 1e-4 and out.point_probs[0, 2].sum() == 0
    assert torch.isfinite(out.loss) and out.point_loss is not None and out.slot_loss is not None
    out.loss.backward()
    assert vis_model.point_head.null_key.grad is not None and vis_model.visual.merger.linear_fc2.weight.grad is not None
    vis_model.zero_grad()


def test_save_load_vision(models, tmp_path):
    _, vis_model, _, _, _ = models
    vis_model.save_pretrained(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["vision_config"]["depth"] == 2 and cfg["point_head"]["dim"] == 256
    m2 = OpenThaiSystemOneForDecision.from_pretrained(tmp_path)
    for (k, a), (_, b) in zip(vis_model.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), k


def test_layout_is_text_compatible(models, tmp_path):
    """The -Vision checkpoint keeps the text line's names; a text-only model loads it (vision keys ignored) with equal text outputs."""
    text_model, vis_model, vtok, _, _ = models
    vk = set(vis_model.state_dict()); tk = set(text_model.state_dict())
    assert tk <= vk, sorted(tk - vk)[:5]
    assert all(k.startswith(("visual.", "point_head.")) for k in vk - tk), sorted(vk - tk)[:5]
    # a text-only model built from the vision config's text part loads the vision state dict with only vision keys unused
    txt_cfg = OpenThaiSystemOneConfig(text_config=vis_model.config.text_config, answer_token_id=vis_model.config.answer_token_id)
    m = OpenThaiSystemOneForDecision(txt_cfg).float().eval()
    missing, unexpected = m.load_state_dict(vis_model.state_dict(), strict=False)
    assert not missing and all(k.startswith(("visual.", "point_head.")) for k in unexpected)
    fmt = Formatter(vtok)
    e = fmt.encode("ticket", {"d": Choice(instructions="dept", criteria={"a": None, "b": None}), "n": Noul(instructions="urgent?")})
    b = collate([e], vtok.pad_token_id or 0); b.pop("labels")
    with torch.no_grad():
        assert torch.allclose(m(**b).probs, vis_model(**b).probs, atol=1e-6)


def test_legacy_vision_checkpoint_conversion(models):
    from openthai_systemone.modeling import convert_legacy_vision_state_dict

    _, vis_model, _, _, _ = models
    sd = vis_model.state_dict()
    legacy = {}
    for k, v in sd.items():
        if k.startswith("model."):
            legacy["model.language_model." + k[6:]] = v
        elif k.startswith("visual."):
            legacy["model.visual." + k[7:]] = v
        elif k == "log_temperature":
            legacy[k] = torch.cat([v, torch.zeros(1)])
        else:
            legacy[k] = v
    back = convert_legacy_vision_state_dict(legacy)
    assert set(back) == set(sd) and all(torch.equal(back[k], sd[k]) for k in sd)


# ------------------------------------------------------------------ client / server
def test_client_point_answer(models, image_processor, tmp_path):
    _, vis_model, vtok, _, _ = models
    from openthai_systemone.client import SystemOneClient

    vis_model.save_pretrained(tmp_path)
    vtok.save_pretrained(tmp_path)
    image_processor.save_pretrained(tmp_path)
    c = SystemOneClient(str(tmp_path), device="cpu")
    assert c.vision
    r = c.system_one("goal: press the yellow button", {"where": {"type": "point", "instructions": "yellow button", "image": "s"},
                                                     "op": {"type": "choice", "instructions": "next op", "criteria": {"CLICK": None, "TYPE": None, "DONE": None}}},
                     images=[{"id": "s", "image": make_image(), "role": "screenshot"}])
    a = r.answers["where"]
    assert a.type == "point" and 0 <= a.x <= 1 and 0 <= a.y <= 1 and a.candidates and a.abstain is not None and a.image == "s"
    assert abs(sum(cd.p for cd in a.candidates) + a.abstain - 1) < 0.5  # candidates cover the thresholded mass only
    assert r.answers["op"].type == "choice" and r.model == "openthai-systemone"
    # order-invariant mode reuses the processed images across permutations
    r2 = c.system_one("s", {"where": {"type": "point", "instructions": "x"}, "many": {"type": "choice", "instructions": "i", "criteria": {str(i): None for i in range(12)}}},
                      images=[{"id": "img", "image": make_image()}])
    assert r2.usage.permutations == 8 and r2.answers["where"].type == "point"


def test_request_validation_and_server(models, image_processor, tmp_path):
    _, vis_model, vtok, _, _ = models
    from fastapi.testclient import TestClient
    from openthai_systemone import server
    import base64, io, os

    vis_model.save_pretrained(tmp_path)
    vtok.save_pretrained(tmp_path)
    image_processor.save_pretrained(tmp_path)
    os.environ["OPENTHAI_SYSTEMONE_MODEL"] = str(tmp_path)
    server.get_client.cache_clear()
    buf = io.BytesIO()
    make_image().save(buf, format="PNG")
    data = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    body = {"state": "screen", "images": [{"id": "s", "data": data}],
            "questions": {"where": {"type": "point", "instructions": "yellow", "image": "s"}, "ok": {"type": "noul", "instructions": "loaded?"}}}
    with TestClient(server.app) as tc:
        r = tc.post("/v1/systemone", json=body)
        assert r.status_code == 200, r.text
        js = r.json()
        assert js["answers"]["where"]["type"] == "point" and "x" in js["answers"]["where"] and "noul" in js["answers"]["ok"]
        bad = dict(body, images=None)
        assert tc.post("/v1/systemone", json=bad).status_code == 422  # point without images
        # a caller must not be able to open files on the server: not as a path, not as data, not as a file URL
        secret = tmp_path / "secret.png"
        make_image().save(secret)
        for img in ({"path": str(secret)}, {"data": str(secret)}, {"url": str(secret)}, {"url": f"file://{secret}"}):
            r = tc.post("/v1/systemone", json=dict(body, images=[{"id": "s", **img}]))
            assert r.status_code == (422 if "path" in img else 400), (img, r.text)
        assert tc.post("/v1/systemone", json=dict(body, images=[{"id": "s", "data": data.partition(",")[2]}])).status_code == 200  # bare base64
    server.get_client.cache_clear()
    os.environ.pop("OPENTHAI_SYSTEMONE_MODEL")


def test_point_refine_zooms_large_landscape_screens(models, image_processor, tmp_path):
    """point_refine re-points on zoomed crops (one extra pass per step) and keeps coordinates in the full image's frame;
    portrait / small images are left alone in adaptive mode."""
    from openthai_systemone.client import SystemOneClient

    _, vis_model, vtok, _, _ = models
    vis_model.save_pretrained(tmp_path); vtok.save_pretrained(tmp_path); image_processor.save_pretrained(tmp_path)
    c = SystemOneClient(str(tmp_path), device="cpu", max_pixels=64 * 64)
    calls = []
    orig = c.system_one_batch
    c.system_one_batch = lambda items, **kw: (calls.append(items[0][2][0]["image"].size if items[0][2] and hasattr(items[0][2][0]["image"], "size") else None), orig(items, **kw))[1]
    q = {"where": {"type": "point", "instructions": "the yellow box", "image": "s"}}
    r = c.system_one("screen", q, images=[{"id": "s", "image": make_image(256, 128), "role": "screenshot"}],
                     point_refine={"steps": 2, "zoom": 0.5, "adaptive": True})
    a = r.answers["where"]
    assert 0.0 <= a.x <= 1.0 and 0.0 <= a.y <= 1.0
    assert len(calls) == 1  # 256x128 * 0.5 = 128x64 < the 200x120 floor: the first zoom is already native detail -> no crop pass
    calls.clear()
    c.system_one("screen", q, images=[{"id": "s", "image": make_image(1024, 512), "role": "screenshot"}], point_refine=True)
    assert calls[1:] == [(512, 256)]  # default: one zoom pass on a half-size crop
    calls.clear()
    c.system_one("screen", q, images=[{"id": "s", "image": make_image(1024, 512), "role": "screenshot"}], point_refine={"steps": 2})
    assert calls[1:] == [(512, 256), (256, 128)]  # two zoom passes
    calls.clear()
    r = c.system_one("screen", q, images=[{"id": "s", "image": make_image(1024, 512), "role": "screenshot"}], point_refine={"cands": 3})
    n_c = min(3, len(r.answers["where"].candidates or [])) or 1
    assert len(calls) == 1 + n_c and 0.0 <= r.answers["where"].x <= 1.0  # one zoom per first-pass candidate
    calls.clear()
    c.system_one("screen", q, images=[{"id": "s", "image": make_image(512, 1024), "role": "screenshot"}], point_refine=True)
    assert len(calls) == 1  # portrait: adaptive mode does not zoom
