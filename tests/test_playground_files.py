"""Playground file uploads: mesh-param detection, the job-artifact picker's data
source, and the multipart parser's filename.

Worth a test file for the same reason test_prune_branch.py is: every failure here is
SILENT. A mesh param mis-detected as a scalar renders a text box again (the bug this
feature fixes); a dropped upload filename turns a .fbx into `application/octet-stream`
and the API can no longer recover the extension, so ComfyUI's loader refuses a file
that looks fine in the UI.

    venv/bin/python -m unittest tests.test_playground_files -v
"""
import asyncio
import os
import tempfile
import unittest

import adapters
import admin
import jobs


# ── adapters.is_file_param / file_params ────────────────────────────────────────

class FileParamDetection(unittest.TestCase):
    def test_param_name_says_mesh(self):
        self.assertTrue(adapters.is_file_param("input_mesh_path",
                                               {"node": "9", "field": "value"}))

    def test_plain_scalar_is_not_a_file(self):
        self.assertFalse(adapters.is_file_param("steps", {"field": "steps"}))

    def test_workflow_field_says_file(self):
        # node-based param name (value_9-style) with a telling workflow field
        self.assertTrue(adapters.is_file_param("x", {"field": "file_path"}))

    def test_image_slot_name_is_not_a_file(self):
        self.assertFalse(adapters.is_file_param("input_image", {"label": "input_image"}))

    def test_label_says_mesh(self):
        # the public label is what a client binds to; the raw param may be node-based
        self.assertTrue(adapters.is_file_param("value_9", {"label": "input_mesh_path"}))

    def test_prompt_is_not_a_file(self):
        self.assertFalse(adapters.is_file_param("prompt", {"label": "prompt"}))

    def test_mesh_settings_are_not_files(self):
        # "mesh" in a name is no file: a string enum (glb / quad) or a number rendered
        # as a file upload in the playground and refused as a "backend path" in the API
        for name in ("mesh_format", "remesh_mode", "mesh_cluster_smooth_strength",
                     "model_file", "remesh_band"):
            self.assertFalse(adapters.is_file_param(name, {"field": name}), name)
        self.assertTrue(adapters.is_file_param("glb_path", {"field": "value"}))


WF = {
    "1": {"class_type": "LoadImage", "inputs": {"image": "ref.png"}},
    "3": {"class_type": "KSampler", "inputs": {"steps": 20}},
    "9": {"class_type": "PrimitiveString", "inputs": {"value": "/mnt/meshes/a.glb"},
          "_meta": {"title": "input_mesh_path"}},
}
MAPPING = {
    "input_image": {"node": "1", "field": "image"},
    "steps": {"node": "3", "field": "steps"},
    "value_9": {"node": "9", "field": "value", "label": "input_mesh_path"},
}


class FileParams(unittest.TestCase):
    def test_only_the_mesh_param(self):
        self.assertEqual(adapters.file_params(WF, MAPPING), ["value_9"])

    def test_image_params_untouched(self):
        self.assertEqual(adapters.image_params(WF, MAPPING), ["input_image"])


# ── jobs.recent_artifacts ───────────────────────────────────────────────────────

class Blob:
    """Duck-type of adapters' GenBlob (the only shape jobs.complete reads)."""
    def __init__(self, data, mime, kind, name=None):
        self.data, self.mime, self.kind, self.name = data, mime, kind, name


PNG = (b"\x89PNG\r\n\x1a\n" + b"\x00" * 8 + b"\x00\x00\x00\x08\x00\x00\x00\x08")


class RecentArtifacts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved = {k: getattr(jobs, k) for k in ("_DB_PATH", "_BLOB_DIR", "_DEFAULT_TTL", "_active")}
        self.addCleanup(lambda: [setattr(jobs, k, v) for k, v in saved.items()])
        jobs.init(os.path.join(self.tmp.name, "jobs.db"),
                  os.path.join(self.tmp.name, "blobs"), 3600)

    def test_results_and_inputs(self):
        jid = jobs.create("img2mesh", "mesh-mia", "comfy-a")
        jobs.set_inputs(jid, {"params": {"steps": 20}}, [("input_image", PNG)])
        jobs.complete(jid, [Blob(b"glTF-ish", "model/gltf-binary", "file", "hero.glb")],
                      {"backend": "comfy-a"})
        rows = jobs.recent_artifacts(limit=60)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["id"], jid)
        self.assertEqual(row["alias"], "mesh-mia")
        self.assertEqual(row["status"], "done")
        self.assertEqual(row["results"][0]["kind"], "file")
        self.assertEqual(row["results"][0]["name"], "hero.glb")
        self.assertEqual(row["inputs"][0]["slot"], "input_image")
        self.assertEqual(row["inputs"][0]["n"], 0)

    def test_unnamed_result_falls_back_to_the_stored_filename(self):
        jid = jobs.create("text2img", "sdxl", "comfy-a")
        jobs.complete(jid, [Blob(PNG, "image/png", "image")], None)
        row = jobs.recent_artifacts()[0]
        self.assertEqual(row["results"][0]["kind"], "image")
        self.assertEqual(row["results"][0]["name"], "0.png")

    def test_chat_rows_stay_out(self):
        jobs.create("response", "gpt-alias", "openai")
        self.assertEqual(jobs.recent_artifacts(), [])

    def test_picker_options_carry_job_id_and_thumbnail(self):
        """The "(from a job…)" picker searches the option text AND value, and shows the
        picked image from the option's thumb url. A label without the short job id, or a
        thumb url that is not the route serving that artifact, fails only in the browser
        (no match / broken thumbnail); a mesh result must carry no thumb at all."""
        jid = jobs.create("img2mesh", "mesh-mia", "comfy-a")
        jobs.set_inputs(jid, {"params": {}}, [("input_image", PNG)])
        jobs.complete(jid, [Blob(PNG, "image/png", "image"),
                            Blob(b"glTF-ish", "model/gltf-binary", "file", "hero.glb")], None)
        opts = admin._pg_history_opts()
        by_val = {v: (lbl, src) for v, lbl, src in opts["image"]}
        lbl, src = by_val[f"{jid}:r:0"]
        self.assertIn(jid[:8], lbl)
        self.assertEqual(src, f"/ui/playground/result/{jid}/0")
        self.assertEqual(by_val[f"{jid}:i:0"][1], f"/ui/job/{jid}/input/0")
        (val, _lbl, src), = opts["file"]
        self.assertEqual((val, src), (f"{jid}:r:1", ""))


# ── admin._multipart keeps the upload filename ──────────────────────────────────

class FakeRequest:
    def __init__(self, body: bytes, ctype: str):
        self._body, self.headers = body, {"content-type": ctype}

    async def body(self) -> bytes:
        return self._body



# ── generate(): what the playground actually POSTs ──────────────────────────────
# The stash survives a model switch on purpose (same-named slots carry over), which
# makes "an alias that cannot consume this input" the interesting case: a mesh left
# behind by a rig alias must not be handed to a text2img alias as a reference IMAGE.
# Reproduced before the fix: body carried images={"input_mesh_path": <glb bytes>}.

MESH_ALIAS = [{"backend": "comfy-a", "task": "mesh2rig",
               "workflow_json": {"9": {"class_type": "PrimitiveString",
                                       "inputs": {"value": "/mnt/m.glb"}}},
               "mapping": {"input_mesh_path": {"node": "9", "field": "value",
                                               "label": "input_mesh_path"}}}]
TXT_ALIAS = [{"backend": "comfy-a", "task": "text2img",
              "workflow_json": {"6": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
                                "3": {"class_type": "KSampler", "inputs": {"steps": 20}}},
              "mapping": {"prompt": {"node": "6", "field": "text"},
                          "steps": {"node": "3", "field": "steps"}}}]


class FakeGenRequest:
    """Just enough Request for admin.generate (multipart body, no session cookie)."""
    base_url = "http://gw/"
    cookies: dict = {}

    def __init__(self, parts):
        b = "----gwtest"
        raw = b""
        for name, val, *fn in parts:
            disp = f'; filename="{fn[0]}"' if fn else ""
            raw += (f'--{b}\r\nContent-Disposition: form-data; name="{name}"{disp}\r\n\r\n'
                    ).encode() + (val if isinstance(val, bytes) else val.encode()) + b"\r\n"
        self._body = raw + f"--{b}--\r\n".encode()
        self.headers = {"content-type": f"multipart/form-data; boundary={b}"}

    async def body(self):
        return self._body


class _GenerateHarness(unittest.TestCase):
    def setUp(self):
        import store
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved_jobs = {k: getattr(jobs, k) for k in ("_DB_PATH", "_BLOB_DIR", "_DEFAULT_TTL", "_active")}
        saved_store = {k: getattr(store, k) for k in ("_DB_PATH", "_active")}
        self.addCleanup(lambda: [setattr(jobs, k, v) for k, v in saved_jobs.items()])
        self.addCleanup(lambda: [setattr(store, k, v) for k, v in saved_store.items()])
        store.init(os.path.join(self.tmp.name, "store.db"))
        jobs.init(os.path.join(self.tmp.name, "jobs.db"),
                  os.path.join(self.tmp.name, "blobs"), 3600)
        store.upsert("mesh-rig", MESH_ALIAS)
        store.upsert("sdxl", TXT_ALIAS)
        self.sent = {}

        class Resp:
            status_code = 200
            text = ""

            def json(self):
                return {"job_id": "job-1"}

        async def fake_self_api(request, method, path, **kw):
            self.sent.clear()
            self.sent.update(kw.get("json") or {})
            return Resp()

        real = admin._self_api
        admin._self_api = fake_self_api
        self.addCleanup(lambda: setattr(admin, "_self_api", real))
        admin._pg_images.clear()
        self.addCleanup(admin._pg_images.clear)

    def _post(self, parts):
        self.sent.clear()                       # so "no API call" stays observable
        return asyncio.run(admin.generate(FakeGenRequest(parts)))


class GenerateBody(_GenerateHarness):
    def test_mesh_upload_rides_as_a_file_not_an_image(self):
        self._post([("model", "mesh-rig"), ("p__input_mesh_path", "/backend/old.glb"),
                    ("file__input_mesh_path", b"GLBBYTES", "hero.glb")])
        self.assertTrue(self.sent["files"]["input_mesh_path"]
                        .startswith("data:model/gltf-binary;base64,"))
        self.assertNotIn("images", self.sent)
        # the upload wins over the typed path — binding the node twice would 400
        self.assertNotIn("input_mesh_path", self.sent.get("params", {}))

    def test_stashed_mesh_never_leaks_into_an_alias_without_upload_fields(self):
        self._post([("model", "mesh-rig"),
                    ("file__input_mesh_path", b"GLBBYTES", "hero.glb")])
        self._post([("model", "sdxl"), ("p__prompt", "a cat"), ("p__steps", "25")])
        self.assertNotIn("images", self.sent)   # ← the bug: images={"input_mesh_path": glb}
        self.assertNotIn("files", self.sent)
        self.assertEqual(self.sent["prompt"], "a cat")
        self.assertEqual(self.sent["params"]["steps"], 25)

    def test_unnamed_mesh_upload_still_carries_its_type(self):
        # a client may send a file part with an EMPTY filename (a part with no
        # filename at all is not a file part for _multipart — it arrives as text)
        self._post([("model", "mesh-rig"), ("file__input_mesh_path", b"GLBBYTES", "")])
        self.assertTrue(self.sent["files"]["input_mesh_path"]
                        .startswith("data:model/gltf-binary;base64,"))

    def test_comfy_booleans_can_flip_both_defaults_without_coercing_strings(self):
        import store
        store.upsert("comfy-flags", [{
            "backend": "comfy-a", "task": "text2img",
            "workflow_json": {"1": {"class_type": "Options", "inputs": {
                "remove_background": True, "force_cuda_rast": False, "literal": "false",
            }}},
            "mapping": {
                "value_1": {"node": "1", "field": "remove_background", "label": "input_remove_background"},
                "value_2": {"node": "1", "field": "force_cuda_rast", "label": "input_force_cuda_rast"},
                "literal": {"node": "1", "field": "literal"},
            },
        }])
        self._post([("model", "comfy-flags"), ("p__value_1", "false"),
                    ("p__value_2", "true"), ("p__literal", "false")])
        self.assertIs(self.sent["params"]["value_1"], False)
        self.assertIs(self.sent["params"]["value_2"], True)
        self.assertEqual(self.sent["params"]["literal"], "false")



# ── Send to Playground carries the seed the job actually ran with ──────────────
# The seed a job ran with is usually DRAWN by the gateway (auto-seed, 🎲 field), so it
# is not in inputs.params. Before the fix the playground got a blank seed, the rerun
# drew a new one, and the image picked in the job log could not be reproduced.

SEED_ALIAS = [{"backend": "comfy-a", "task": "text2img",
               "workflow_json": {"3": {"class_type": "KSampler", "inputs": {"seed": 0}},
                                 "7": {"class_type": "PrimitiveInt", "inputs": {"value": 0}},
                                 "8": {"class_type": "PrimitiveInt", "inputs": {"value": 0}}},
               "mapping": {"prompt": {"node": "6", "field": "text"},
                           "value_7": {"node": "7", "field": "value", "label": "Seed"},
                           "value_8": {"node": "8", "field": "value", "random": True}}}]


class SendToPlaygroundSeed(unittest.TestCase):
    def setUp(self):
        import store
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        saved_jobs = {k: getattr(jobs, k) for k in ("_DB_PATH", "_BLOB_DIR", "_DEFAULT_TTL", "_active")}
        saved_store = {k: getattr(store, k) for k in ("_DB_PATH", "_active")}
        self.addCleanup(lambda: [setattr(jobs, k, v) for k, v in saved_jobs.items()])
        self.addCleanup(lambda: [setattr(store, k, v) for k, v in saved_store.items()])
        store.init(os.path.join(self.tmp.name, "store.db"))
        jobs.init(os.path.join(self.tmp.name, "jobs.db"),
                  os.path.join(self.tmp.name, "blobs"), 3600)
        store.upsert("seeded", SEED_ALIAS)
        self.addCleanup(admin._pg_images.clear)

    def _send(self, params, meta):
        from urllib.parse import parse_qs, urlsplit
        jid = jobs.create("text2img", "seeded", "comfy-a")
        jobs.merge_meta(jid, {"inputs": {"prompt": "a cat", "params": params}})
        jobs.complete(jid, [Blob(b"\x89PNG\r\n\x1a\n", "image/png", "image")], meta)
        resp = asyncio.run(admin.job_to_playground(jid, FakeGenRequest([])))
        return {k: v[0] for k, v in parse_qs(urlsplit(resp.headers["location"]).query).items()}

    def test_drawn_seed_and_dice_field_land(self):
        q = self._send({}, {"seed": 1234567, "random": {"8.value": 42}})
        self.assertEqual(q["p__value_7"], "1234567")   # auto-seed on the param labelled Seed
        self.assertEqual(q["p__value_8"], "42")        # 🎲 request field by node.field
        self.assertEqual(q["p__prompt"], "a cat")

    def test_client_seed_still_lands(self):
        q = self._send({"Seed": 77}, {"seed": 77})
        self.assertEqual(q["p__value_7"], "77")
        self.assertNotIn("p__value_8", q)


class DrawnFieldsStayBlank(unittest.TestCase):
    """The playground SENDS every filled field. A drawn field prefilled with the
    workflow's value (seed 123456) therefore ran every playground job with that one
    seed, while the API drew a fresh one — a 🎲 field that never rolled."""

    def setUp(self):
        # Hermetic store: the form lists aliases; an un-init()ed store would open
        # whatever store.db sits in the cwd (or create an empty one there).
        import store
        saved = (store._DB_PATH, store._active, store._MASTER_KEY)
        tmp = tempfile.TemporaryDirectory()

        def restore():
            store._DB_PATH, store._active, store._MASTER_KEY = saved
            tmp.cleanup()
        self.addCleanup(restore)
        store._MASTER_KEY = os.urandom(32)
        store.init(os.path.join(tmp.name, "store.db"))

    def _input(self, html, name):
        import re
        return re.search(r'<input[^>]*name="%s"[^>]*>' % name, html).group(0)

    def test_no_default_for_drawn_params(self):
        self.assertEqual(admin._alias_defaults(SEED_ALIAS[0]), {})   # value_7 = Seed, value_8 = 🎲

    def test_blank_with_placeholder_until_a_value_is_sent(self):
        cand = SEED_ALIAS[0]
        html = admin._playground_form([{"id": "seeded", "name": "seeded", "group": "Aliases"}],
                                      {"model": "seeded", "value_7": "", "value_8": "42"}, cand)
        seed = self._input(html, "p__value_7")
        self.assertIn('value=""', seed)
        self.assertIn("🎲 random", seed)
        self.assertIn('value="42"', self._input(html, "p__value_8"))   # Send to Playground value


# ── Send to Playground → another alias: WHICH reference image goes out ──────────
# Prod 2026-11-14: a Multiview job (slot input_image_front) sent to the Playground,
# switched to Trellis2-Low (slot input_image), Generate — and the job ran with an OLD
# upload. The stash only ever ADDED the job's image, so an earlier input_image entry
# still matched Trellis2-Low by name and won; nothing on the page showed which picture
# was kept. Now Send to Playground replaces the kept images with the job's, a slot
# nothing matches by name takes the kept images in order, and "✓ kept" shows a thumb.

PNG_OLD = b"\x89PNG\r\n\x1a\n" + b"OLD-UPLOAD"
PNG_JOB = b"\x89PNG\r\n\x1a\n" + b"JOB-FRONT"
PNG_BACK = b"\x89PNG\r\n\x1a\n" + b"JOB-BACK"


def _img_alias(*slots):
    wf = {str(i): {"class_type": "LoadImage", "inputs": {"image": "x.png"}}
          for i, _ in enumerate(slots, 1)}
    return [{"backend": "comfy-a", "task": "img2mesh", "workflow_json": wf,
             "mapping": {s: {"node": str(i), "field": "image"} for i, s in enumerate(slots, 1)}}]


class SendToPlaygroundImages(_GenerateHarness):
    def setUp(self):
        super().setUp()
        import store
        store.upsert("multiview", _img_alias("input_image_front", "input_image_back"))
        store.upsert("low", _img_alias("input_image"))
        store.upsert("pair", _img_alias("image1", "image2"))

    def _send_job(self, refs):
        jid = jobs.create("img2mesh", "multiview", "comfy-a")
        jobs.set_inputs(jid, {"params": {}}, refs)
        asyncio.run(admin.job_to_playground(jid, FakeGenRequest([])))
        return jid

    def test_job_image_beats_an_older_upload_on_another_alias(self):
        self._post([("model", "low"), ("img__input_image", PNG_OLD, "old.png")])
        self._send_job([("input_image_front", PNG_JOB)])
        self._post([("model", "low")])
        self.assertEqual(self.sent["images"],                 # ← the bug: PNG_OLD went out
                         {"input_image": admin.base64.b64encode(PNG_JOB).decode()})

    def test_rerun_of_the_job_alias_sends_only_the_jobs_images(self):
        self._post([("model", "multiview"), ("img__input_image_back", PNG_OLD, "old.png")])
        self._send_job([("input_image_front", PNG_JOB)])
        self._post([("model", "multiview")])
        self.assertEqual(set(self.sent["images"]), {"input_image_front"})

    def test_first_kept_image_fills_a_differently_named_single_slot(self):
        self._send_job([("input_image_front", PNG_JOB), ("input_image_back", PNG_BACK)])
        self._post([("model", "low")])
        self.assertEqual(admin.base64.b64decode(self.sent["images"]["input_image"]), PNG_JOB)

    def test_a_name_match_turns_the_order_fallback_off(self):
        stash = admin._pg_images.setdefault("default", {})
        stash["input_image_front"] = ("a.png", PNG_JOB)
        stash["image1"] = ("b.png", PNG_BACK)
        self._post([("model", "pair")])
        self.assertEqual(set(self.sent["images"]), {"image1"})   # image2 stays empty

    def test_clear_on_a_carried_slot_drops_it(self):
        self._send_job([("input_image_front", PNG_JOB)])
        self._post([("model", "low"), ("clear__input_image", "on")])
        self.assertNotIn("images", self.sent)
        self._post([("model", "low")])                          # and it stays gone
        self.assertNotIn("images", self.sent)

    def test_send_to_playground_keeps_a_kept_mesh(self):
        admin._pg_images.setdefault("default", {})["input_mesh_path"] = ("hero.glb", b"GLBBYTES")
        self._send_job([("input_image_front", PNG_JOB)])
        self.assertIn("input_mesh_path", admin._pg_images["default"])

    def test_kept_row_shows_the_thumbnail_of_what_will_be_sent(self):
        import store
        self._send_job([("input_image_front", PNG_JOB)])
        kept = dict(admin._pg_images["default"])
        html = admin._playground_form([{"id": "low", "name": "low", "group": "Aliases"}],
                                      {"model": "low"}, store.get("low")[0], kept=kept)
        self.assertIn("✓ kept", html)
        self.assertIn('src="/ui/playground/kept/input_image_front?v=', html)
        resp = asyncio.run(admin.playground_kept("input_image_front", FakeGenRequest([])))
        self.assertEqual(resp.body, PNG_JOB)
        self.assertEqual(resp.media_type, "image/png")


class MultipartFilename(unittest.TestCase):
    def test_file_part_carries_its_name(self):
        b = "----gwtest"
        body = (
            f"--{b}\r\n"
            'Content-Disposition: form-data; name="model"\r\n\r\n'
            "mesh-mia\r\n"
            f"--{b}\r\n"
            'Content-Disposition: form-data; name="file__input_mesh_path"; filename="hero.glb"\r\n'
            "Content-Type: model/gltf-binary\r\n\r\n"
            "GLBBYTES\r\n"
            f"--{b}--\r\n"
        ).encode()
        f = asyncio.run(admin._multipart(FakeRequest(body, f'multipart/form-data; boundary={b}')))
        self.assertEqual(f["model"], "mesh-mia")
        self.assertEqual(f["file__input_mesh_path"], b"GLBBYTES")
        self.assertEqual(f["file__input_mesh_path__filename"], "hero.glb")
        self.assertNotIn("model__filename", f)      # scalar parts stay single keys


if __name__ == "__main__":
    unittest.main()
