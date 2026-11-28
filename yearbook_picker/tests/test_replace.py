"""Tests for retouched-photo replacement: scaling, rounding and relation rules.

Relation-flip cases below were derived from the geometry of independent
half-up rounding (``round(x*s) + round(w*s) != round((x+w)*s)``), which lets
all six transitions between 完整包含 / 截断 / 互不相交 occur in practice.
"""
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402

from app.app import create_app  # noqa: E402
from app.replace import (ReplacementError, face_crop_relation,  # noqa: E402
                         plan_replacement, round_half_up,
                         same_aspect_ratio, scale_rect)
from app.storage import Store  # noqa: E402


def make_image(width, height, color=(120, 160, 220)):
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    buf.seek(0)
    return buf


def one_face_image(width=100, height=100):
    """One face (10,10,20x20) and crops covering all three relations."""
    return {
        "id": "img1", "filename": "g.png", "file": "img1.r1.png", "revision": 1,
        "width": width, "height": height,
        "faces": [{"id": "f1", "name": "Alice", "x": 10, "y": 10, "w": 20, "h": 20}],
        "crops": [
            {"id": "c1", "x": 5, "y": 5, "w": 30, "h": 30},    # contains f1
            {"id": "c2", "x": 15, "y": 15, "w": 30, "h": 30},  # truncates f1
            {"id": "c3", "x": 60, "y": 60, "w": 20, "h": 20},  # disjoint
        ],
    }


class RelationTests(unittest.TestCase):
    def test_three_relations(self):
        face = {"x": 10, "y": 10, "w": 20, "h": 20}
        self.assertEqual(
            face_crop_relation(face, {"x": 5, "y": 5, "w": 30, "h": 30}),
            "contained")
        self.assertEqual(
            face_crop_relation(face, {"x": 15, "y": 15, "w": 30, "h": 30}),
            "truncated")
        self.assertEqual(
            face_crop_relation(face, {"x": 60, "y": 60, "w": 20, "h": 20}),
            "disjoint")

    def test_edge_touching_is_disjoint(self):
        # rectangles sharing only an edge/corner do not intersect
        face = {"x": 10, "y": 10, "w": 10, "h": 10}
        self.assertEqual(
            face_crop_relation(face, {"x": 20, "y": 10, "w": 10, "h": 10}),
            "disjoint")


class ScalingTests(unittest.TestCase):
    def test_round_half_up(self):
        self.assertEqual(round_half_up(0.5), 1)
        self.assertEqual(round_half_up(1.5), 2)
        self.assertEqual(round_half_up(2.4), 2)
        self.assertEqual(round_half_up(0.49), 0)

    def test_same_aspect_ratio(self):
        self.assertTrue(same_aspect_ratio(100, 50, 200, 100))
        self.assertTrue(same_aspect_ratio(900, 500, 180, 100))
        self.assertFalse(same_aspect_ratio(100, 50, 101, 50))

    def test_scale_rect_rounds_each_field_independently(self):
        rect = {"x": 3, "y": 7, "w": 5, "h": 9}
        # 3*0.5=1.5->2, 7*0.5=3.5->4, 5*0.5=2.5->3, 9*0.5=4.5->5 (half up)
        self.assertEqual(scale_rect(rect, 0.5, 0.5),
                         {"x": 2, "y": 4, "w": 3, "h": 5})

    def test_plan_scales_boxes_and_keeps_relations_at_uniform_factor(self):
        plan = plan_replacement(one_face_image(), 200, 200)
        self.assertEqual(plan["faces"][0],
                         {"id": "f1", "name": "Alice", "x": 20, "y": 20,
                          "w": 40, "h": 40})
        self.assertEqual(plan["crops"][0],
                         {"id": "c1", "x": 10, "y": 10, "w": 60, "h": 60})
        self.assertEqual([c["id"] for c in plan["crops"]], ["c1", "c2", "c3"])
        face = plan["faces"][0]
        self.assertEqual(
            [face_crop_relation(face, c) for c in plan["crops"]],
            ["contained", "truncated", "disjoint"])

    def test_non_uniform_but_matching_ratio(self):
        image = one_face_image(200, 100)
        plan = plan_replacement(image, 100, 50)
        self.assertEqual(plan["faces"][0],
                         {"id": "f1", "name": "Alice", "x": 5, "y": 5,
                          "w": 10, "h": 10})

    def test_aspect_ratio_mismatch_is_rejected(self):
        with self.assertRaises(ReplacementError) as ctx:
            plan_replacement(one_face_image(100, 100), 101, 100)
        self.assertIn("宽高比不一致", ctx.exception.message)
        self.assertEqual(ctx.exception.problems, [])

    def test_zero_area_box_is_reported_and_cancels(self):
        # 100 -> 40: width 1 * 0.4 = 0.4 -> 0
        image = {
            "id": "i", "width": 100, "height": 100,
            "faces": [{"id": "f2", "name": "Bob", "x": 50, "y": 50, "w": 1, "h": 10}],
            "crops": [],
        }
        with self.assertRaises(ReplacementError) as ctx:
            plan_replacement(image, 40, 40)
        self.assertEqual(ctx.exception.problems[0]["kind"], "face")
        self.assertEqual(ctx.exception.problems[0]["id"], "f2")
        self.assertIn("缩成 0", ctx.exception.problems[0]["reason"])

    def test_out_of_bounds_box_is_reported(self):
        # 20 -> 21: x=10 -> 10.5 -> 11 and w=10 -> 10.5 -> 11, so 11+11=22 > 21
        image = {
            "id": "i", "width": 20, "height": 20,
            "faces": [{"id": "f1", "name": "A", "x": 10, "y": 0, "w": 10, "h": 10}],
            "crops": [],
        }
        with self.assertRaises(ReplacementError) as ctx:
            plan_replacement(image, 21, 21)
        self.assertTrue(any(p["kind"] == "face" and "越界" in p["reason"]
                            for p in ctx.exception.problems))

    def test_relation_flip_contained_to_truncated(self):
        # 60 -> 3: crop (0,40) contains face (10,40); rescaled crop spans 0..2
        # while the face spans 1..3 -> the crop now cuts the face.
        image = {
            "id": "i", "width": 60, "height": 60,
            "faces": [{"id": "f1", "name": "A", "x": 10, "y": 0, "w": 30, "h": 60}],
            "crops": [{"id": "c1", "x": 0, "y": 0, "w": 40, "h": 60}],
        }
        self.assertEqual(face_crop_relation(image["faces"][0], image["crops"][0]),
                         "contained")
        with self.assertRaises(ReplacementError) as ctx:
            plan_replacement(image, 3, 3)
        rel = [p for p in ctx.exception.problems if p["kind"] == "relation"]
        self.assertEqual(len(rel), 1)
        self.assertEqual((rel[0]["from"], rel[0]["to"]),
                         ("contained", "truncated"))
        self.assertEqual(rel[0]["face_id"], "f1")
        self.assertEqual(rel[0]["crop_id"], "c1")

    def test_relation_flip_disjoint_to_truncated(self):
        # 60 -> 3: face (10..40) and crop (40..50) only share an edge (disjoint);
        # rescaled face spans 1..3 and crop 2..3 -> they overlap (truncated).
        image = {
            "id": "i", "width": 60, "height": 60,
            "faces": [{"id": "f1", "name": "A", "x": 10, "y": 0, "w": 30, "h": 60}],
            "crops": [{"id": "c1", "x": 40, "y": 0, "w": 10, "h": 60}],
        }
        self.assertEqual(face_crop_relation(image["faces"][0], image["crops"][0]),
                         "disjoint")
        with self.assertRaises(ReplacementError) as ctx:
            plan_replacement(image, 3, 3)
        rel = [p for p in ctx.exception.problems if p["kind"] == "relation"][0]
        self.assertEqual((rel["from"], rel["to"]), ("disjoint", "truncated"))

    def test_relation_flip_truncated_to_disjoint(self):
        # 60 -> 2: face (0..16) and crop (15..30) overlap (truncated);
        # rescaled they become 0..1 and 1..2, only edge-touching (disjoint).
        image = {
            "id": "i", "width": 60, "height": 60,
            "faces": [{"id": "f1", "name": "A", "x": 0, "y": 0, "w": 16, "h": 60}],
            "crops": [{"id": "c1", "x": 15, "y": 0, "w": 15, "h": 60}],
        }
        self.assertEqual(face_crop_relation(image["faces"][0], image["crops"][0]),
                         "truncated")
        with self.assertRaises(ReplacementError) as ctx:
            plan_replacement(image, 2, 2)
        rel = [p for p in ctx.exception.problems if p["kind"] == "relation"][0]
        self.assertEqual((rel["from"], rel["to"]), ("truncated", "disjoint"))

    def test_multiple_problems_are_all_reported(self):
        # 60 -> 2: one zero-area face (w=1 -> 0.33 -> 0) plus a relation flip.
        image = {
            "id": "i", "width": 60, "height": 60,
            "faces": [
                {"id": "f1", "name": "A", "x": 0, "y": 0, "w": 16, "h": 60},
                {"id": "f2", "name": "B", "x": 40, "y": 0, "w": 1, "h": 60},
            ],
            "crops": [{"id": "c1", "x": 15, "y": 0, "w": 15, "h": 60}],
        }
        with self.assertRaises(ReplacementError) as ctx:
            plan_replacement(image, 2, 2)
        kinds = {p["kind"] for p in ctx.exception.problems}
        self.assertEqual(kinds, {"face", "relation"})


class ReplacementHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(self.tmp.name)
        self.app = create_app(self.store)
        self.client = self.app.test_client()
        self.token = self.client.get("/api/state").get_json()["token"]
        self.headers = {"X-State-Token": self.token}

    def tearDown(self):
        self.tmp.cleanup()

    def _refresh(self):
        self.token = self.client.get("/api/state").get_json()["token"]
        self.headers = {"X-State-Token": self.token}

    def _upload(self, size, name="g.png", color=(120, 160, 220)):
        res = self.client.post(
            "/api/images", headers=self.headers,
            data={"image": (make_image(*size, color=color), name)},
            content_type="multipart/form-data")
        self.assertEqual(res.status_code, 200, res.get_data(as_text=True))
        self._refresh()
        return res.get_json()["state"]["images"][-1]["id"]

    def _post_json(self, path, payload):
        res = self.client.post(path, headers={**self.headers,
                                              "Content-Type": "application/json"},
                               json=payload)
        if res.status_code == 200:
            self._refresh()
        return res

    def _replace(self, image_id, size, color=(200, 90, 90)):
        return self.client.post(
            f"/api/images/{image_id}/replace", headers=self.headers,
            data={"image": (make_image(*size, color=color), "retouched.png")},
            content_type="multipart/form-data")

    def test_happy_path_scales_boxes_and_serves_new_bytes(self):
        image_id = self._upload((100, 100))
        self._post_json(f"/api/images/{image_id}/faces",
                        {"name": "Alice", "x": 10, "y": 10, "w": 20, "h": 20})
        self._post_json(f"/api/images/{image_id}/crops",
                        {"x": 5, "y": 5, "w": 30, "h": 30})

        res = self._replace(image_id, (200, 200))
        self.assertEqual(res.status_code, 200, res.get_data(as_text=True))
        self._refresh()
        image = self.client.get("/api/state").get_json()["state"]["images"][0]
        self.assertEqual((image["width"], image["height"]), (200, 200))
        self.assertEqual(image["revision"], 2)
        self.assertEqual((image["faces"][0]["x"], image["faces"][0]["y"],
                          image["faces"][0]["w"], image["faces"][0]["h"]),
                         (20, 20, 40, 40))
        self.assertEqual((image["crops"][0]["x"], image["crops"][0]["y"],
                          image["crops"][0]["w"], image["crops"][0]["h"]),
                         (10, 10, 60, 60))

        # the raw endpoint now serves the retouched bytes (new dimensions/color)
        raw = self.client.get(f"/api/raw/{image_id}")
        self.assertEqual(raw.status_code, 200)
        with Image.open(io.BytesIO(raw.data)) as im:
            self.assertEqual(im.size, (200, 200))
            self.assertEqual(im.getpixel((0, 0)), (200, 90, 90))

        # only the new coherent image/state set remains on disk
        files = sorted(os.listdir(self.store.uploads_dir))
        self.assertEqual(files, [image["file"]])
        self.assertTrue(files[0].endswith(".r2.png"))

    def test_replacement_can_be_repeated_and_revisions_accumulate(self):
        image_id = self._upload((100, 100))
        self._post_json(f"/api/images/{image_id}/faces",
                        {"name": "Alice", "x": 10, "y": 10, "w": 20, "h": 20})
        self.assertEqual(self._replace(image_id, (200, 200)).status_code, 200)
        self._refresh()
        self.assertEqual(self._replace(image_id, (50, 50)).status_code, 200)
        self._refresh()
        image = self.client.get("/api/state").get_json()["state"]["images"][0]
        self.assertEqual(image["revision"], 3)
        self.assertTrue(image["file"].endswith(".r3.png"))
        self.assertEqual((image["faces"][0]["x"], image["faces"][0]["w"]), (5, 10))
        self.assertEqual(sorted(os.listdir(self.store.uploads_dir)), [image["file"]])

    def test_aspect_ratio_mismatch_returns_422_and_keeps_everything(self):
        image_id = self._upload((100, 100))
        self._post_json(f"/api/images/{image_id}/faces",
                        {"name": "Alice", "x": 10, "y": 10, "w": 20, "h": 20})
        before_token = self.token
        before_files = sorted(os.listdir(self.store.uploads_dir))

        res = self._replace(image_id, (150, 100))
        self.assertEqual(res.status_code, 422)
        self.assertIn("宽高比不一致", res.get_json()["error"])
        self.assertEqual(res.get_json()["problems"], [])

        # nothing changed: token, files and boxes all untouched
        self.assertEqual(self.client.get("/api/state").get_json()["token"],
                         before_token)
        self.assertEqual(sorted(os.listdir(self.store.uploads_dir)), before_files)
        image = self.client.get("/api/state").get_json()["state"]["images"][0]
        self.assertEqual((image["width"], image["height"]), (100, 100))
        self.assertEqual(image["revision"], 1)

    def test_relation_change_returns_422_with_box_level_problems(self):
        image_id = self._upload((60, 60))
        self._post_json(f"/api/images/{image_id}/faces",
                        {"name": "Alice", "x": 0, "y": 0, "w": 16, "h": 60})
        self._post_json(f"/api/images/{image_id}/crops",
                        {"x": 15, "y": 0, "w": 15, "h": 60})  # truncated
        res = self._replace(image_id, (2, 2))  # truncated -> disjoint
        self.assertEqual(res.status_code, 422)
        problems = res.get_json()["problems"]
        rel = [p for p in problems if p["kind"] == "relation"][0]
        self.assertEqual((rel["from"], rel["to"]), ("truncated", "disjoint"))
        self.assertIn("截断", rel["reason"])
        self.assertIn("互不相交", rel["reason"])
        # original box coordinates still in place
        image = self.client.get("/api/state").get_json()["state"]["images"][0]
        self.assertEqual(image["crops"][0]["x"], 15)
        self.assertEqual(image["revision"], 1)

    def test_zero_area_returns_422_and_names_the_box(self):
        image_id = self._upload((100, 100))
        self._post_json(f"/api/images/{image_id}/faces",
                        {"name": "Bob", "x": 50, "y": 50, "w": 1, "h": 10})
        res = self._replace(image_id, (40, 40))
        self.assertEqual(res.status_code, 422)
        problems = res.get_json()["problems"]
        self.assertEqual(problems[0]["kind"], "face")
        self.assertEqual(problems[0]["name"], "Bob")
        self.assertIn("Bob", problems[0]["reason"])

    def test_out_of_bounds_returns_422_and_keeps_original(self):
        image_id = self._upload((20, 20))
        self._post_json(f"/api/images/{image_id}/faces",
                        {"name": "A", "x": 10, "y": 0, "w": 10, "h": 10})
        res = self._replace(image_id, (21, 21))
        self.assertEqual(res.status_code, 422)
        self.assertIn("越界", res.get_json()["problems"][0]["reason"])
        image = self.client.get("/api/state").get_json()["state"]["images"][0]
        self.assertEqual((image["width"], image["height"]), (20, 20))

    def test_concurrent_edit_during_replace_is_conflict_409(self):
        image_id = self._upload((100, 100))
        self._post_json(f"/api/images/{image_id}/faces",
                        {"name": "Alice", "x": 10, "y": 10, "w": 20, "h": 20})
        stale_headers = dict(self.headers)
        # another client mutates the roster while this replacement upload was
        # in flight; the in-lock token re-check must reject the stale request
        self._post_json("/api/roster", {"roster": ["Alice", "Bob"]})
        res = self.client.post(
            f"/api/images/{image_id}/replace", headers=stale_headers,
            data={"image": (make_image(200, 200), "r.png")},
            content_type="multipart/form-data")
        self.assertEqual(res.status_code, 409)
        self.assertIn("刷新", res.get_json()["error"])
        # the stale replacement must not have touched the image
        image = self.client.get("/api/state").get_json()["state"]["images"][0]
        self.assertEqual(image["revision"], 1)
        self.assertEqual((image["width"], image["height"]), (100, 100))

    def test_non_png_and_missing_image_rejected(self):
        image_id = self._upload((100, 100))
        res = self.client.post(
            f"/api/images/{image_id}/replace", headers=self.headers,
            data={"image": (io.BytesIO(b"gif89a"), "x.gif")},
            content_type="multipart/form-data")
        self.assertEqual(res.status_code, 400)
        res = self._replace("img_does_not_exist", (200, 200))
        self.assertEqual(res.status_code, 404)

    def test_other_photos_and_roster_survive_replacement(self):
        first = self._upload((100, 100), name="a.png", color=(10, 20, 30))
        second = self._upload((100, 100), name="b.png", color=(40, 50, 60))
        self._post_json("/api/roster", {"roster": ["Alice"]})
        self._post_json(f"/api/images/{first}/faces",
                        {"name": "Alice", "x": 10, "y": 10, "w": 20, "h": 20})
        self._post_json(f"/api/images/{first}/crops",
                        {"x": 0, "y": 0, "w": 50, "h": 50})
        self._post_json(f"/api/images/{second}/faces",
                        {"name": "Alice", "x": 0, "y": 0, "w": 10, "h": 10})

        res = self._replace(first, (200, 200))
        self.assertEqual(res.status_code, 200)
        self._refresh()
        state = self.client.get("/api/state").get_json()["state"]
        self.assertEqual(state["roster"], ["Alice"])
        by_id = {im["id"]: im for im in state["images"]}
        self.assertEqual((by_id[second]["width"], by_id[second]["height"]),
                         (100, 100))
        self.assertEqual(by_id[second]["faces"][0]["w"], 10)
        # the untouched photo keeps its original bytes
        raw = self.client.get(f"/api/raw/{second}").data
        with Image.open(io.BytesIO(raw)) as im:
            self.assertEqual(im.getpixel((0, 0)), (40, 50, 60))

    def test_replace_invalidates_old_downloads(self):
        image_id = self._upload((100, 100))
        self._post_json("/api/roster", {"roster": ["Alice"]})
        self._post_json(f"/api/images/{image_id}/faces",
                        {"name": "Alice", "x": 10, "y": 10, "w": 20, "h": 20})
        self._post_json(f"/api/images/{image_id}/crops",
                        {"x": 0, "y": 0, "w": 90, "h": 90})
        old_token = self.token
        self.assertEqual(
            self.client.get(f"/api/download/{old_token}").status_code, 200)
        self.assertTrue(self.store.zip_path(old_token).exists())

        res = self._replace(image_id, (200, 200))
        self.assertEqual(res.status_code, 200)
        self._refresh()
        self.assertFalse(self.store.zip_path(old_token).exists())
        self.assertEqual(
            self.client.get(f"/api/download/{old_token}").status_code, 410)
        self.assertEqual(
            self.client.get(f"/api/download/{self.token}").status_code, 200)

    def test_orphan_files_from_a_crash_are_collected_on_restart(self):
        image_id = self._upload((100, 100))
        self._replace(image_id, (200, 200))
        self._refresh()
        state = self.client.get("/api/state").get_json()["state"]
        current_file = state["images"][0]["file"]

        # simulate a crash after writing the new file but before the state
        # swap: an unreferenced .r3.png appears while state still points at r2
        orphan = self.store.write_image_file(image_id, 3,
                                             make_image(300, 300).read())
        self.assertTrue(orphan.exists())

        # a fresh store over the same data dir heals the orphan
        revived = Store(self.tmp.name)
        self.assertFalse(orphan.exists())
        # staged tmp files from a failed/crashed write are collected too
        tmp = self.store.uploads_dir / f"{image_id}.r4.png.deadbeef.tmp"
        tmp.write_bytes(b"not-a-png")
        Store(self.tmp.name)
        self.assertFalse(tmp.exists())
        # the committed image/box set is still the coherent r2 pair
        state2 = revived.load_state()
        self.assertEqual(state2["images"][0]["file"], current_file)
        self.assertEqual((state2["images"][0]["width"],
                          state2["images"][0]["height"]), (200, 200))
        self.assertEqual(sorted(os.listdir(revived.uploads_dir)), [current_file])

    def test_write_failure_keeps_original_image_and_boxes(self):
        image_id = self._upload((100, 100))
        self._post_json(f"/api/images/{image_id}/faces",
                        {"name": "Alice", "x": 10, "y": 10, "w": 20, "h": 20})
        before_token = self.token
        before_files = sorted(os.listdir(self.store.uploads_dir))

        def boom(*_args, **_kwargs):
            raise OSError("disk full")

        self.store.write_image_file = boom  # type: ignore[assignment]
        res = self._replace(image_id, (200, 200))
        self.assertEqual(res.status_code, 500)
        self.assertIn("写入失败", res.get_json()["error"])

        # original image, boxes, token and files are all intact
        self.assertEqual(self.client.get("/api/state").get_json()["token"],
                         before_token)
        self.assertEqual(sorted(os.listdir(self.store.uploads_dir)), before_files)
        image = self.client.get("/api/state").get_json()["state"]["images"][0]
        self.assertEqual((image["width"], image["height"]), (100, 100))
        self.assertEqual(image["revision"], 1)
        self.assertEqual(image["faces"][0]["w"], 20)

    def test_legacy_state_without_revision_is_migrated_on_open(self):
        # write an old-format data dir by hand: <id>.png plus state without
        # file/revision keys (the layout shipped before replacement existed)
        old_blob = make_image(80, 80).read()
        legacy_state = {
            "roster": ["Alice"],
            "images": [{
                "id": "img_legacy", "filename": "old.png",
                "width": 80, "height": 80,
                "faces": [{"id": "face_1", "name": "Alice",
                           "x": 1, "y": 2, "w": 3, "h": 4}],
                "crops": [{"id": "crop_1", "x": 0, "y": 0, "w": 10, "h": 10}],
            }],
        }
        (self.store.uploads_dir / "img_legacy.png").write_bytes(old_blob)
        self.store.state_path.write_text(json.dumps(legacy_state), encoding="utf-8")

        revived = Store(self.tmp.name)  # constructor performs the migration
        state = revived.load_state()
        image = state["images"][0]
        self.assertEqual(image["file"], "img_legacy.r1.png")
        self.assertEqual(image["revision"], 1)
        self.assertTrue((revived.uploads_dir / "img_legacy.r1.png").exists())
        self.assertFalse((revived.uploads_dir / "img_legacy.png").exists())
        self.assertEqual(sorted(os.listdir(revived.uploads_dir)),
                         ["img_legacy.r1.png"])
        # the migrated photo still serves through the app
        res = self.client.get("/api/raw/img_legacy")
        self.assertEqual(res.status_code, 200)
        with Image.open(io.BytesIO(res.data)) as im:
            self.assertEqual(im.size, (80, 80))

    def test_restart_reads_only_coherent_new_new_set(self):
        image_id = self._upload((100, 100))
        self._post_json(f"/api/images/{image_id}/faces",
                        {"name": "Alice", "x": 10, "y": 10, "w": 20, "h": 20})
        self._replace(image_id, (200, 200))
        # reopening the store (as a restart would) must yield new-new only
        revived = Store(self.tmp.name)
        image = revived.load_state()["images"][0]
        self.assertEqual((image["width"], image["height"]), (200, 200))
        self.assertTrue(revived.upload_path(image).exists())
        self.assertEqual(image["faces"][0]["w"], 40)
        self.assertEqual(len(list(revived.uploads_dir.glob("*.png"))), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
