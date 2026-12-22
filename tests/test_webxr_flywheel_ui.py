"""Unit tests for DOOM_SCAN WebXR Scanner (web/index.html) and PC Twin Preview (web/preview.html)."""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = REPO_ROOT / "web" / "index.html"
PREVIEW_HTML = REPO_ROOT / "web" / "preview.html"

VOID_TAGS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
}


class _StructureParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: list[str] = []
        self.tag_stack: list[str] = []
        self.unmatched_closes: list[str] = []
        self.scripts: list[tuple[str, str]] = []
        self._in_script = False
        self._script_type = ""
        self._script_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if "id" in attr_map and attr_map["id"]:
            self.ids.append(attr_map["id"])
        if tag not in VOID_TAGS:
            self.tag_stack.append(tag)
        if tag == "script":
            self._in_script = True
            self._script_type = (attr_map.get("type") or "").strip().lower()
            self._script_buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._in_script:
            self.scripts.append((self._script_type, "".join(self._script_buf)))
            self._in_script = False
            self._script_buf = []
        if tag in VOID_TAGS:
            return
        if self.tag_stack and self.tag_stack[-1] == tag:
            self.tag_stack.pop()
        else:
            self.unmatched_closes.append(tag)

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._script_buf.append(data)


def _check_js_delimiters(js_code: str) -> tuple[bool, str]:
    """Scan JS code for balanced (), [], {} outside comments, strings, and simple regexes."""
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    i = 0
    n = len(js_code)
    state = "code"  # code | line_comment | block_comment | single | double | template

    while i < n:
        ch = js_code[i]
        nxt = js_code[i + 1] if i + 1 < n else ""

        if state == "line_comment":
            if ch == "\n":
                state = "code"
            i += 1
            continue

        if state == "block_comment":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 2
                continue
            i += 1
            continue

        if state in ("single", "double", "template"):
            if ch == "\\":
                i += 2
                continue
            if (state == "single" and ch == "'") or (state == "double" and ch == '"') or (state == "template" and ch == "`"):
                state = "code"
            i += 1
            continue

        # state == "code"
        if ch == "/" and nxt == "/":
            state = "line_comment"
            i += 2
            continue
        if ch == "/" and nxt == "*":
            state = "block_comment"
            i += 2
            continue
        if ch == "'":
            state = "single"
            i += 1
            continue
        if ch == '"':
            state = "double"
            i += 1
            continue
        if ch == "`":
            state = "template"
            i += 1
            continue
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != pairs[ch]:
                return False, f"Unmatched closing '{ch}' at offset {i}"
            stack.pop()
        i += 1

    if state not in ("code", "line_comment"):
        return False, f"Unclosed JS literal/comment state: {state}"
    if stack:
        return False, f"Unclosed JS delimiters remaining: {''.join(stack)}"
    return True, "ok"


class TestWebXRFlywheelUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.index_text = INDEX_HTML.read_text(encoding="utf-8")
        cls.preview_text = PREVIEW_HTML.read_text(encoding="utf-8")

    def _assert_valid_html_and_js(self, html_text: str, label: str) -> _StructureParser:
        self.assertTrue(html_text.lstrip().startswith("<!DOCTYPE html>"), f"{label}: missing DOCTYPE")
        for conflict in ("<<<<<<<", "=======", ">>>>>>>"):
            self.assertNotIn(conflict, html_text, f"{label}: merge conflict marker found")

        parser = _StructureParser()
        parser.feed(html_text)
        parser.close()

        self.assertEqual(parser.unmatched_closes, [], f"{label}: unmatched closing tags {parser.unmatched_closes}")
        self.assertEqual(parser.tag_stack, [], f"{label}: unclosed tags {parser.tag_stack}")

        # Unique DOM IDs
        dupes = [elem_id for elem_id in set(parser.ids) if parser.ids.count(elem_id) > 1]
        self.assertEqual(dupes, [], f"{label}: duplicate DOM IDs {dupes}")

        # Valid importmap JSON and balanced JS delimiters
        importmaps = [body for stype, body in parser.scripts if stype == "importmap"]
        self.assertGreaterEqual(len(importmaps), 1, f"{label}: missing importmap script")
        for im in importmaps:
            parsed = json.loads(im)
            self.assertIn("imports", parsed)
            self.assertIn("three", parsed["imports"])

        modules = [body for stype, body in parser.scripts if stype == "module"]
        self.assertGreaterEqual(len(modules), 1, f"{label}: missing module script")
        for mod in modules:
            ok, msg = _check_js_delimiters(mod)
            self.assertTrue(ok, f"{label}: JS syntax delimiter check failed: {msg}")
        return parser

    def test_html_and_js_structure_valid(self) -> None:
        self._assert_valid_html_and_js(self.index_text, "web/index.html")
        self._assert_valid_html_and_js(self.preview_text, "web/preview.html")

    def test_index_preserves_existing_pixel8a_features(self) -> None:
        for token in (
            "XRWebGLBinding.prototype.getDepthInformation",
            "btn-start-depth",
            "btn-start-safe",
            "SAFE MODE",
            "/api/scan/delta",
            "/api/client-log",
            "btn-ar-mesh",
            "btn-floor",
            "btn-reset",
            "btn-exit",
        ):
            self.assertIn(token, self.index_text, f"web/index.html missing preserved token: {token}")

    def test_index_doorframe_align_and_calibration_gate(self) -> None:
        for token in (
            "2-PT DOORFRAME",
            "/api/doorframe-align",
            "0.813",
            "corner_a",
            "corner_b",
            "expected_width_m",
            "/api/calibration-gate",
            "prev_pose",
            "curr_pose",
            "0.20",
            "15",
            "nbv_prompts",
            "FOG OF WAR",
            "SCALE LOCK",
        ):
            self.assertIn(token, self.index_text, f"web/index.html missing doorframe/calibration token: {token}")

    def test_index_quick_cluster_teaching_bar_and_archetypes(self) -> None:
        for token in (
            "/api/flywheel/feedback",
            "/api/compound-collider",
            "Approve",
            "Rescan Under (NBV)",
            "Detail It",
            "approved",
            "rescan_under_nbv",
            "detail_visual",
            "wall_plane",
            "box_solid",
            "slab_with_legs",
            "under_clearance_cut",
        ):
            self.assertIn(token, self.index_text, f"web/index.html missing flywheel teaching token: {token}")

    def test_preview_preserves_existing_controls_and_blender_push(self) -> None:
        for token in (
            "tab-3d",
            "tab-2d",
            "btn-sample",
            "btn-clear",
            "/api/preview",
            "/api/push-blender",
            ":9876",
            "blender-badge",
            "blender-log",
        ):
            self.assertIn(token, self.preview_text, f"web/preview.html missing preserved token: {token}")

    def test_preview_staged_lod_compound_colliders_and_fog_of_war(self) -> None:
        for token in (
            "L0 Walls",
            "L1 Fog-of-War",
            "L2 Compound Colliders",
            "wall_plane",
            "box_solid",
            "slab_with_legs",
            "under_clearance_cut",
            "UNKNOWN",
            "0.14",
        ):
            self.assertIn(token, self.preview_text, f"web/preview.html missing LoD/collider token: {token}")

    def test_preview_doorframe_accidental_ruler_and_flywheel_endpoints(self) -> None:
        for token in (
            "/api/doorframe-align",
            "/api/accidental-ruler",
            "/api/calibration-gate",
            "/api/compound-collider",
            "/api/flywheel/feedback",
            "outlet_switch_plate",
            "interior_doorframe",
            "soda_can",
            "us_letter_paper",
            "kitchen_counter",
            "0.813",
            "Approve",
            "Rescan Under (NBV)",
            "Detail It (Visual)",
            "rescan_under_nbv",
            "detail_visual",
        ):
            self.assertIn(token, self.preview_text, f"web/preview.html missing flywheel/ruler token: {token}")

    def test_preview_toy_soldier_sandbox_and_multiplayer_export(self) -> None:
        for token in (
            "0.11",
            "Toy-Soldier",
            "/api/multiplayer-twin",
            "Export Async Multiplayer Twin (No Camera Frames)",
            "camera_frames_included",
            "privacy_safe",
        ):
            self.assertIn(token, self.preview_text, f"web/preview.html missing toy-soldier/export token: {token}")
        self.assertIsNotNone(
            re.search(r"TOY_SOLDIER_HEIGHT_M\s*=\s*0\.11", self.preview_text),
            "web/preview.html missing TOY_SOLDIER_HEIGHT_M = 0.11 constant",
        )


if __name__ == "__main__":
    unittest.main()
