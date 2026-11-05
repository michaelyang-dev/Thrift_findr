"""Retake the report's demo screenshot (reports/final/figures/demo_images.png) with the model the app serves now.

    THRIFTFINDR_DEVICE=cpu .venv/bin/python app/app.py --port 7861 &      # the app, on the CPU
    .venv/bin/python scripts/demo_screenshot.py [OUT.png]                  # needs playwright + its chromium

Uploads the four test photos of product 1263363 (the coat of the report's caption), picks the category, clicks
Identify, waits for the price, and captures the app down to its notes at 2x, cropped to the app's content. The
screenshot shows Fashion-Gen photos, so it is git-ignored (*_images.*); re-check the caption in sections/demo.tex
after retaking it, since it quotes what the screenshot shows.
"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parents[1]
PHOTOS = [str(REPO / f"data/processed/fashiongen/images/1263363_{i}.jpg") for i in (1, 2, 3, 4)]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "reports/final/figures/demo_images.png"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1250, "height": 1000}, device_scale_factor=2)
    page.goto("http://127.0.0.1:7861", wait_until="networkidle")
    page.locator("input[type=file]").first.set_input_files(PHOTOS)
    page.wait_for_timeout(1500)
    page.get_by_label("Category").click()
    page.get_by_role("option", name="Jackets & coats").click()
    page.get_by_role("button", name="Identify").click()
    page.get_by_text("Retail price (MSRP) estimate").wait_for(timeout=120_000)
    page.wait_for_timeout(3000)  # galleries load their images
    # the app's top part, down to the end of the right-hand column (as the original screenshot)
    box = page.locator("text=Notes on the photos").locator("xpath=ancestor::*[contains(@class,'block')][1]").bounding_box()
    height = int(box["y"] + box["height"] + 12) if box else 970
    page.screenshot(path=str(OUT), clip={"x": 0, "y": 0, "width": 1250, "height": height}, full_page=True)
    # crop the white margins of the centred app
    from PIL import Image, ImageOps
    im = Image.open(OUT).convert("RGB")
    bbox = ImageOps.invert(im).getbbox()
    if bbox:
        pad = 24
        im = im.crop((max(bbox[0] - pad, 0), max(bbox[1] - pad, 0), min(bbox[2] + pad, im.width), min(bbox[3] + pad, im.height)))
        im.save(OUT)
    print("wrote", OUT, im.size)
    browser.close()
