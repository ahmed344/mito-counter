"""Offline browser checks. Run with the optional Playwright and Chromium tooling."""

import json
import tempfile
import unittest
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


def write_fixture(directory):
    """Populate a small, isolated two-field example, independent of study data."""
    from PIL import Image

    root = Path(directory)
    template = Path(__file__).resolve().parents[1] / "visualizations/review.html"
    (root / "review.html").write_bytes(template.read_bytes())
    for name in ("images", "masks"):
        (root / name).mkdir()
    configs = ["4", "4-1", "4-2", "4-8", "4-1-2-8"]
    event = {"x": 103, "y": 105, "span": 160, "kind": "added", "base": [], "test": [2]}
    other = {"x": 70, "y": 50, "span": 180, "kind": "agreement", "base": [1], "test": [1]}
    profile = {
        "id": 1,
        "x": 70,
        "y": 50,
        "area": 0.125,
        "source": 4,
        "votes": [4],
        "paths": [[40, 40, 100, 40, 100, 60, 40, 60]],
    }
    added = {
        "id": 2,
        "x": 103,
        "y": 105,
        "area": 0.015,
        "source": 1,
        "votes": [1],
        "paths": [[83, 85, 123, 85, 123, 125, 83, 125]],
    }
    mask = {
        "labels": {k: [profile, added] if k != "4" else [profile] for k in configs},
        "events": {k: [event, other] for k in configs[1:]},
        "tissue": [[0, 0, 110, 0, 110, 110, 0, 110]],
        "owned": [],
        "mixed": [],
    }
    fields = []
    queue = []
    for i, code in enumerate(("F-abc", "F-def")):
        Image.new("L", (256, 256), 135).save(root / "images" / (code + ".jpg"))
        (root / "masks" / (code + ".js")).write_text(
            f"window.MASKS=window.MASKS||{{}};window.MASKS[{json.dumps(code)}]={json.dumps(mask)};"
        )
        stats = {
            k: {
                "count": len(mask["labels"][k]),
                "added": int(k != "4"),
                "agreement": 1,
                "single": len(mask["labels"][k]),
            }
            for k in configs
        }
        fields.append(
            {
                "code": code,
                "stats": stats,
                "qc": i == 1,
                "excluded": i * 0.1,
                "flags": ["ambiguous_border"] if i else [],
            }
        )
        queue.append(dict(event, id="q" + str(i), code=code, config=configs[i + 1], swap=i == 0))
    data = {
        "run": "fixture",
        "size": 256,
        "nm": 2.18,
        "configs": configs,
        "fields": fields,
        "queue": queue,
        "additions": {"4-1": {"1": [["F-abc", 2], ["F-def", 2]]}},
    }
    (root / "data.js").write_text("window.PILOT=" + json.dumps(data) + ";")


@unittest.skipIf(sync_playwright is None, "UI checks require Playwright and Chromium")
class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        write_fixture(tmp.name)
        manager = sync_playwright().start()
        self.addCleanup(manager.stop)
        browser = manager.chromium.launch()
        self.addCleanup(browser.close)
        self.page = browser.new_page(viewport={"width": 1366, "height": 768})
        self.page.set_default_timeout(4000)
        self.errors = []
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        self.page.goto((Path(tmp.name) / "review.html").as_uri())
        self.page.wait_for_function("() => ready && document.getElementById('zoom').textContent")

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def test_support_across_fields_and_mask_checks(self):
        page = self.page
        page.click("#compareTab")
        page.click("#unblind")
        page.click("#sourceRows button")
        page.wait_for_function("() => ready && series && current.test[0]===2")
        page.click("#nextSource")
        page.wait_for_function("() => ready && field.code==='F-def'")
        self.assertIn("2 of 2", page.inner_text("#sourcePosition"))
        page.keyboard.press("ArrowLeft")
        page.wait_for_function("() => ready && field.code==='F-abc'")
        page.click("#exitSeries")
        page.click("#qcLabel")
        page.click("#qcFields button:last-child")
        page.wait_for_function("() => ready && field.code==='F-def' && !outlines")
        self.assertIn("10.00% excluded", page.inner_text("#fieldInfo"))
        self.assertIn("ambiguous border", page.inner_text("#fieldInfo"))
        page.click("#reviewTab")
        page.wait_for_function("() => ready && inReview() && outlines && !series")
        self.assertNotIn("ambiguous border", page.inner_text("body"))

    def test_blind_then_export(self):
        page = self.page
        text = page.inner_text("body")
        for label in ("4×", "Added", "4-1", "votes", "scale", "baseline"):
            self.assertNotIn(label, text)
        self.assertTrue(page.is_disabled("#reveal"))
        self.assertTrue(page.is_visible("#emptyB"))
        self.assertFalse(page.is_visible("#emptyA"))
        page.click("#flagA")
        page.check("#targets input")
        page.check("#issues input[value=Split]")
        page.click("#applyFlag")
        self.assertTrue(page.is_disabled("#reveal"))
        page.keyboard.press("3")
        page.wait_for_selector("#reveal:enabled")
        self.assertNotIn("4×", page.inner_text("body"))
        page.click("#reveal")
        self.assertIn("4× + 1×", page.inner_text("#labelA"))
        page.keyboard.press("Enter")
        page.wait_for_function("() => ready && index===1")
        self.assertNotIn("4×", page.inner_text("body"))
        self.assertTrue(page.is_visible("#emptyA"))
        page.reload()
        page.wait_for_function("() => ready && index===1")
        page.click("[data-value=both]")
        self.assertEqual(page.inner_text("#percent"), "100%")
        with page.expect_download() as downloaded:
            page.click("#download")
        payload = downloaded.value.path().read_bytes()
        parsed = json.loads(payload)
        first = parsed["records"]["q0"]
        self.assertEqual(first["verdict"], "B")
        self.assertEqual(first["falsePositives"]["A"], [2])
        self.assertEqual(first["issues"]["A"], ["Split"])
        self.assertIsNotNone(first["revealedAt"])
        page.keyboard.press("5")
        page.on("dialog", lambda d: d.accept())
        page.set_input_files(
            "#file", {"name": "test.json", "mimeType": "application/json", "buffer": payload}
        )
        page.wait_for_function("() => review.records.q1.verdict==='both'")
        bad = {
            "name": "bad.json",
            "mimeType": "application/json",
            "buffer": b'{"version":1,"run":"other"}',
        }
        page.set_input_files("#file", bad)
        page.wait_for_function(
            "() => document.getElementById('message').textContent.includes('Import failed')"
        )
        self.assertEqual(page.evaluate("review.records.q1.verdict"), "both")
        page.click("#compareTab")
        page.click("#unblind")
        self.assertEqual(
            page.locator("#outcomeRows tr:first-child td").all_text_contents()[1:3], ["1", "0"]
        )
        self.assertEqual(page.locator("#stats tr:nth-child(2) td:last-child").text_content(), "1")

    def test_compare_and_navigate(self):
        page = self.page
        initial = page.inner_text("#zoom")
        page.click("#plus")
        page.wait_for_function("v => document.getElementById('zoom').textContent!==v", arg=initial)
        page.keyboard.press("r")
        page.wait_for_function("v => document.getElementById('zoom').textContent===v", arg=initial)
        box = page.locator("#canvasA").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 25, y + 25)
        page.mouse.up()
        self.assertLess(page.evaluate("view.x"), 103)
        page.keyboard.press("r")
        page.wait_for_function("() => view.x===103")
        page.keyboard.press("o")
        page.locator("#emptyB").wait_for(state="hidden")
        page.click("#compareTab")
        self.assertTrue(page.is_visible("#gate"))
        page.keyboard.press("Escape")
        self.assertTrue(page.is_hidden("#summary"))
        page.click("#compareTab")
        page.click("#unblind")
        self.assertEqual(page.locator("#stats tr").count(), 5)
        self.assertIn("4× baseline", page.inner_text("#labelA"))
        # The expanded scale-support chart can place the canvas below the fold.
        page.locator("#canvasB").scroll_into_view_if_needed()
        box = page.locator("#canvasB").bounding_box()
        zoom = page.evaluate("view.zoom")
        page.mouse.click(
            box["x"] + box["width"] / 2 - 25 * zoom, box["y"] + box["height"] / 2 - 23 * zoom
        )
        self.assertIn("Added", page.inner_text("#detailHead"))
        page.select_option("#config", "4-1-2-8")
        page.select_option("#kind", "single")
        self.assertIn("Added", page.inner_text("#detailHead"))
        page.click("#nextEvent")
        self.assertIn("Agreement", page.inner_text("#detailHead"))
        page.select_option("#layer", "tissue")
        self.assertIn("fibre area", page.inner_text("#fieldInfo"))
        page.click("#nextField")
        page.wait_for_function("() => ready && field.code==='F-def'")
        page.click("#reviewTab")
        page.wait_for_function("() => ready && field.code==='F-abc'")
        self.assertNotIn("4×", page.inner_text("body"))
        for width, height in ((1440, 900), (1100, 800), (720, 1024), (390, 844)):
            page.set_viewport_size({"width": width, "height": height})
            self.assertLessEqual(page.evaluate("document.body.scrollWidth"), width)


if __name__ == "__main__":
    unittest.main()
