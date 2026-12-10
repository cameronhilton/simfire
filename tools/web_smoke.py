"""Headless smoke test for the browser viewer's scenario loading (not part of the gate).

Checks that a scenario switch racing a bundle fetch ends on the newest pick, that the render
loop survives Reset during a load, and that a missing bundle shows an error the viewer
recovers from. Needs Python Playwright with Chromium (`pip install playwright &&
playwright install chromium`), a built `web/simfire.wasm` (tools/build_web.sh) and exported
scenarios in web/scenarios/, including a replay bundle named post-*:

    python3 -m http.server -d web 8791 &
    python3 tools/web_smoke.py [URL]      # exits 0 on PASS
"""

import sys

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8791/"


def pick(page, value: str) -> None:
    page.evaluate(
        "v => { const s = document.querySelector('#scenario');"
        " s.value = v; s.dispatchEvent(new Event('change')); }",
        value,
    )


def loop_alive(page) -> bool:
    """The app's render loop clears `dirty`; a dead loop leaves it set."""
    page.evaluate("() => { simfire.dirty = true; }")
    page.wait_for_timeout(500)
    return page.evaluate("() => simfire.dirty === false")


def main() -> int:
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(URL)
        page.wait_for_function("window.simfire && window.simfire.sim", timeout=60000)
        opts = page.eval_on_selector_all("#scenario option", "os => os.map(o => o.value)")
        proc = next(o for o in opts if not o.startswith("bundle:"))
        replay = next(o for o in opts if o.startswith("bundle:post"))

        # Pick the replay bundle, then a procedural scenario before it loads: the latter wins.
        pick(page, replay)
        pick(page, proc)
        page.wait_for_timeout(4000)
        race = page.evaluate(
            "() => ({replay: !!simfire.replay, sim: !!simfire.sim, name: simfire.meta?.name})"
        )
        print("switch during load ->", race)
        race_ok = race["sim"] and not race["replay"]

        # Reset while a bundle loads must not stop the render loop.
        pick(page, replay)
        page.evaluate("() => document.querySelector('#reset')?.click()")
        page.wait_for_function("window.simfire.sim && window.simfire.replay", timeout=60000)
        alive = loop_alive(page)
        print("loop alive after reset during load ->", alive)

        # A missing bundle shows an HTTP error, and a later valid pick still works.
        page.evaluate(
            "() => document.querySelector('#scenario')"
            ".add(new Option('missing', 'bundle:does-not-exist'))"
        )
        pick(page, "bundle:does-not-exist")
        page.wait_for_timeout(1500)
        err = page.evaluate("() => document.querySelector('#error').textContent")
        shown = page.evaluate("() => !document.querySelector('#error').hidden")
        print("missing bundle ->", shown, err)
        pick(page, proc)
        page.wait_for_function("window.simfire.sim", timeout=30000)
        recovered = loop_alive(page) and page.evaluate(
            "() => document.querySelector('#error').hidden"
        )
        print("recovers ->", recovered)
        print("page errors:", errors)
        browser.close()
    ok = race_ok and alive and shown and "HTTP 404" in err and recovered and not errors
    print("RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
