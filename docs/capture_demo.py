"""
One-off script to capture UI screenshots for the README demo GIF.
Requires the backend running at localhost:8000 (for the /schemes call the
sidebar makes on load). Not part of the app -- a docs-generation helper.
"""

import time
from pathlib import Path

from playwright.sync_api import sync_playwright
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend" / "index.html"
FRAMES_DIR = Path(__file__).resolve().parent / "_frames"
FRAMES_DIR.mkdir(exist_ok=True)

VIEWPORT = {"width": 1280, "height": 800}


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport=VIEWPORT)
        page.goto(f"file:///{FRONTEND}")
        page.wait_for_selector("#welcome", state="visible")
        time.sleep(1.5)  # let the scheme list finish loading + orb animation settle

        page.screenshot(path=FRAMES_DIR / "1_welcome.png")

        # Open language dropdown -> switch to Hindi
        page.select_option("#lang-select", "hi")
        time.sleep(0.3)
        page.screenshot(path=FRAMES_DIR / "2_hindi.png")

        # Back to English, open the scheme browser drawer
        page.select_option("#lang-select", "en")
        page.click("#sidebar-toggle")
        page.wait_for_selector("#sidebar.open")
        time.sleep(0.5)
        page.screenshot(path=FRAMES_DIR / "3_schemes.png")

        # Close drawer, type a question
        page.click("#sidebar-close")
        page.fill("#question", "What benefits does the Palanhar Yojana provide?")
        time.sleep(0.3)
        page.screenshot(path=FRAMES_DIR / "4_typed.png")

        browser.close()

    frame_files = sorted(FRAMES_DIR.glob("*.png"))
    frames = [Image.open(f).convert("P", palette=Image.ADAPTIVE) for f in frame_files]
    durations = [1800, 1600, 1800, 2200]
    out_path = ROOT / "docs" / "demo.gif"
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Wrote {out_path} ({out_path.stat().st_size // 1024}KB)")


if __name__ == "__main__":
    main()
