"""Flask application: roster / photo / box editing, solving and downloads."""
from __future__ import annotations

import io

from flask import (Flask, abort, jsonify, render_template, request, send_file,
                   url_for)
from PIL import Image

from . import imaging
from .replace import ReplacementError, plan_replacement
from .solver import MAX_CROPS_PER_IMAGE, MAX_IMAGES, summarize, valid_rect
from .storage import Store


def create_app(store: Store | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB request cap
    store = store or Store()

    class ApiError(Exception):
        def __init__(self, message: str, status: int = 400, extra: dict | None = None):
            super().__init__(message)
            self.status = status
            self.extra = extra

    @app.errorhandler(ApiError)
    def _api_error(err: ApiError):
        payload = {"error": str(err)}
        if err.extra:
            payload.update(err.extra)
        return jsonify(payload), err.status

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _view() -> tuple[dict, str, dict]:
        state = store.load_state()
        token = store.calc_token(state)
        result = summarize(state)
        return state, token, result

    def _json_state(message: str = ""):
        state, token, result = _view()
        payload = {"state": state, "token": token, "solver": result}
        if message:
            payload["message"] = message
        return jsonify(payload)

    def _require_token(req) -> None:
        token = req.headers.get("X-State-Token") or (req.get_json(silent=True) or {}).get("token")
        _, current, _ = _view()
        if not token or token != current:
            raise ApiError("状态已过期：素材、框或名单已被修改，请刷新后重试。", 409)

    def _rect_payload(data: dict, image: dict) -> dict:
        rect = {k: data.get(k) for k in ("x", "y", "w", "h")}
        try:
            rect = {k: int(v) for k, v in rect.items()}
        except (TypeError, ValueError):
            raise ApiError("坐标必须是整数（原图像素）")
        if not valid_rect(rect, image["width"], image["height"]):
            raise ApiError("矩形越界或面积为 0，请按原图像素重新填写")
        return rect

    # ------------------------------------------------------------------ #
    # pages
    # ------------------------------------------------------------------ #
    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/state")
    def get_state():
        return _json_state()

    # ------------------------------------------------------------------ #
    # roster
    # ------------------------------------------------------------------ #
    @app.post("/api/roster")
    def set_roster():
        _require_token(request)
        data = request.get_json(force=True)
        names = data.get("roster")
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ApiError("roster 必须是字符串数组")
        with store.lock:
            state = store.load_state()
            # trim, drop empties, keep first occurrence of each name
            seen: set[str] = set()
            cleaned: list[str] = []
            for raw in names:
                name = raw.strip()
                if name and name not in seen:
                    seen.add(name)
                    cleaned.append(name)
            state["roster"] = cleaned
            store.save_state(state)
        return _json_state("名单已保存")

    # ------------------------------------------------------------------ #
    # images
    # ------------------------------------------------------------------ #
    @app.post("/api/images")
    def upload_image():
        _require_token(request)
        upload = request.files.get("image")
        if upload is None or not upload.filename:
            raise ApiError("缺少图片文件")
        if not upload.filename.lower().endswith(".png"):
            raise ApiError("仅支持 PNG 文件")
        with store.lock:
            state = store.load_state()
            if len(state["images"]) >= MAX_IMAGES:
                raise ApiError(f"最多上传 {MAX_IMAGES} 张照片")
            if any(im["filename"] == upload.filename for im in state["images"]):
                raise ApiError("同名文件已存在")
            blob = upload.read()
            try:
                with Image.open(io.BytesIO(blob)) as im:
                    if im.format != "PNG":
                        raise ApiError("文件不是有效的 PNG 图片")
                    width, height = im.size
            except (OSError, ValueError) as exc:
                raise ApiError(f"无法解析 PNG：{exc}")
            image_id = store.new_id("img")
            revision = 1
            store.write_image_file(image_id, revision, blob)
            state["images"].append({
                "id": image_id, "filename": upload.filename,
                "file": store.image_filename(image_id, revision),
                "revision": revision,
                "width": width, "height": height,
                "faces": [], "crops": [],
            })
            store.save_state(state)
        return _json_state("照片已上传")

    @app.delete("/api/images/<image_id>")
    def delete_image(image_id: str):
        _require_token(request)
        with store.lock:
            state = store.load_state()
            image = store.find_image(state, image_id)
            if image is None:
                raise ApiError("图片不存在", 404)
            state["images"] = [im for im in state["images"] if im["id"] != image_id]
            path = store.upload_path(image)
            if path.exists():
                path.unlink()
            store.save_state(state)
            store.garbage_collect_images()
        return _json_state("照片已删除")

    # ------------------------------------------------------------------ #
    # photo replacement (retouched version of the same framing)
    # ------------------------------------------------------------------ #
    def _parse_png(upload) -> tuple[bytes, int, int]:
        if upload is None or not upload.filename:
            raise ApiError("缺少图片文件")
        if not upload.filename.lower().endswith(".png"):
            raise ApiError("仅支持 PNG 文件")
        blob = upload.read()
        try:
            with Image.open(io.BytesIO(blob)) as im:
                if im.format != "PNG":
                    raise ApiError("文件不是有效的 PNG 图片")
                new_w, new_h = im.size
        except (OSError, ValueError) as exc:
            raise ApiError(f"无法解析 PNG：{exc}")
        return blob, new_w, new_h

    @app.post("/api/images/<image_id>/replace")
    def replace_image(image_id: str):
        _require_token(request)
        upload = request.files.get("image")
        # Parse the upload AND run the geometric validation outside the lock:
        # roster saves and edits on other photos must not wait for either.
        blob, new_w, new_h = _parse_png(upload)
        snapshot = store.load_state()
        snapshot_image = store.find_image(snapshot, image_id)
        if snapshot_image is None:
            raise ApiError("图片不存在", 404)
        try:
            plan = plan_replacement(snapshot_image, new_w, new_h)
        except ReplacementError as exc:
            raise ApiError(exc.message, 422, {"problems": exc.problems})

        with store.lock:
            # Re-check inside the lock: the photo or its annotations may have
            # changed while we were reading/validating (another tab / client).
            _, current_token, _ = _view()
            request_token = request.headers.get("X-State-Token")
            if not request_token or request_token != current_token:
                raise ApiError(
                    "这张照片或它的标注在换图过程中已被修改，已取消换图，请刷新页面后重试。",
                    409)

            state = store.load_state()
            image = store.find_image(state, image_id)
            if image is None:
                raise ApiError("图片不存在", 404)
            # Token equality means the state (and this image) is unchanged, so
            # the plan computed outside the lock still applies; re-run it as a
            # cheap defensive check against any same-token in-place tampering.
            try:
                plan = plan_replacement(image, new_w, new_h)
            except ReplacementError as exc:
                raise ApiError(exc.message, 422, {"problems": exc.problems})

            # Commit sequence: write the new immutable file, then atomically
            # swap state.json to point at it. A crash at any point leaves only
            # a coherent old-old or new-new pair on disk.
            new_revision = int(image.get("revision", 1)) + 1
            new_file = store.image_filename(image_id, new_revision)
            old_file = image.get("file")
            try:
                store.write_image_file(image_id, new_revision, blob)

                image["file"] = new_file
                image["revision"] = new_revision
                image["width"] = plan["width"]
                image["height"] = plan["height"]
                image["faces"] = plan["faces"]
                image["crops"] = plan["crops"]
                store.save_state(state)
            except OSError as exc:
                # Either the new file or the state swap failed to write.
                # state.json was never swapped, so the committed image and
                # boxes stay untouched; GC removes any staged orphan later.
                store.garbage_collect_images()
                raise ApiError(f"写入失败，已保留原图和原框：{exc}", 500)

            # Best-effort cleanup of the now-unreferenced old file. If this
            # fails (or the process dies first), startup GC removes it.
            if old_file and old_file != new_file:
                old_path = store.uploads_dir / old_file
                try:
                    if old_path.exists():
                        old_path.unlink()
                        store._fsync_dir(store.uploads_dir)
                except OSError:
                    pass
            store.garbage_collect_images()
        return _json_state("已换入修图版，人脸框与候选裁切框已按新尺寸换算")

    # ------------------------------------------------------------------ #
    # faces
    # ------------------------------------------------------------------ #
    @app.post("/api/images/<image_id>/faces")
    def add_face(image_id: str):
        _require_token(request)
        data = request.get_json(force=True)
        name = str(data.get("name", "")).strip()
        if not name:
            raise ApiError("姓名不能为空")
        with store.lock:
            state = store.load_state()
            image = store.find_image(state, image_id)
            if image is None:
                raise ApiError("图片不存在", 404)
            rect = _rect_payload(data, image)
            image["faces"].append({"id": store.new_id("face"), "name": name, **rect})
            store.save_state(state)
        return _json_state("人脸框已添加")

    @app.put("/api/faces/<face_id>")
    def update_face(face_id: str):
        _require_token(request)
        data = request.get_json(force=True)
        with store.lock:
            state = store.load_state()
            found = None
            for image in state["images"]:
                found = next((f for f in image["faces"] if f["id"] == face_id), None)
                if found:
                    target_image = image
                    break
            if found is None:
                raise ApiError("人脸框不存在", 404)
            if "name" in data:
                name = str(data["name"]).strip()
                if not name:
                    raise ApiError("姓名不能为空")
                found["name"] = name
            rect = _rect_payload(data, target_image)
            found.update(rect)
            store.save_state(state)
        return _json_state("人脸框已更新")

    @app.delete("/api/faces/<face_id>")
    def delete_face(face_id: str):
        _require_token(request)
        with store.lock:
            state = store.load_state()
            for image in state["images"]:
                before = len(image["faces"])
                image["faces"] = [f for f in image["faces"] if f["id"] != face_id]
                if len(image["faces"]) != before:
                    break
            else:
                raise ApiError("人脸框不存在", 404)
            store.save_state(state)
        return _json_state("人脸框已删除")

    # ------------------------------------------------------------------ #
    # crops
    # ------------------------------------------------------------------ #
    @app.post("/api/images/<image_id>/crops")
    def add_crop(image_id: str):
        _require_token(request)
        data = request.get_json(force=True)
        with store.lock:
            state = store.load_state()
            image = store.find_image(state, image_id)
            if image is None:
                raise ApiError("图片不存在", 404)
            if len(image["crops"]) >= MAX_CROPS_PER_IMAGE:
                raise ApiError(f"每张原图最多 {MAX_CROPS_PER_IMAGE} 个候选裁切框")
            rect = _rect_payload(data, image)
            image["crops"].append({"id": store.new_id("crop"), **rect})
            store.save_state(state)
        return _json_state("候选裁切框已添加")

    @app.put("/api/crops/<crop_id>")
    def update_crop(crop_id: str):
        _require_token(request)
        data = request.get_json(force=True)
        with store.lock:
            state = store.load_state()
            found = None
            for image in state["images"]:
                found = next((c for c in image["crops"] if c["id"] == crop_id), None)
                if found:
                    target_image = image
                    break
            if found is None:
                raise ApiError("裁切框不存在", 404)
            rect = _rect_payload(data, target_image)
            found.update(rect)
            store.save_state(state)
        return _json_state("预览已刷新")

    @app.delete("/api/crops/<crop_id>")
    def delete_crop(crop_id: str):
        _require_token(request)
        with store.lock:
            state = store.load_state()
            for image in state["images"]:
                before = len(image["crops"])
                image["crops"] = [c for c in image["crops"] if c["id"] != crop_id]
                if len(image["crops"]) != before:
                    break
            else:
                raise ApiError("裁切框不存在", 404)
            store.save_state(state)
        return _json_state("裁切框已删除")

    # ------------------------------------------------------------------ #
    # sample / reset
    # ------------------------------------------------------------------ #
    @app.post("/api/sample")
    def load_sample():
        _require_token(request)
        with store.lock:
            state = imaging.generate_sample(store)
            store.save_state(state)
        return _json_state("已载入合成样例")

    @app.post("/api/reset")
    def reset_all():
        _require_token(request)
        with store.lock:
            store.clear_uploads()
            store.save_state({"roster": [], "images": []})
            store.garbage_collect_images()
        return _json_state("已清空全部素材")

    # ------------------------------------------------------------------ #
    # preview / download (token-gated: stale tokens are rejected)
    # ------------------------------------------------------------------ #
    def _resolve_token(token: str) -> tuple[dict, str]:
        state = store.load_state()
        current = store.calc_token(state)
        if token != current:
            abort(410, description="该链接已失效：名单、素材或框有改动，请用当前页面重新预览/下载。")
        return state, current

    @app.get("/api/raw/<image_id>")
    def raw_image(image_id):
        state = store.load_state()
        image = store.find_image(state, image_id)
        if image is None:
            abort(404)
        path = store.upload_path(image)
        if not path.exists():
            abort(404)
        return send_file(path, mimetype="image/png")

    @app.get("/api/preview/<token>/<image_id>/<crop_id>")
    def preview_crop(token, image_id, crop_id):
        state, _ = _resolve_token(token)
        image = store.find_image(state, image_id)
        if image is None:
            abort(404)
        crop = next((c for c in image["crops"] if c["id"] == crop_id), None)
        if crop is None:
            abort(404)
        try:
            png = imaging.render_crop_png(store.upload_path(image), crop)
        except ValueError:
            abort(400)
        return send_file(io.BytesIO(png), mimetype="image/png")

    @app.get("/api/download/<token>")
    def download_zip(token):
        state, current = _resolve_token(token)
        result = summarize(state)
        if not result["solutions"]:
            abort(409, description="当前状态无解，无法下载。")
        zip_path = store.zip_path(current)
        if not zip_path.exists():
            imaging.build_solution_zip(store, state, result["solutions"][0], current)
        return send_file(zip_path, mimetype="application/zip",
                         as_attachment=True, download_name=f"yearbook_{current[:12]}.zip")

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    return app


def main() -> None:  # pragma: no cover
    create_app().run(host="0.0.0.0", port=8000, debug=False)


if __name__ == "__main__":  # pragma: no cover
    main()
