"""Headless smoke test of the browser viewer (`web/`): an opt-in gate step.

Builds `web/simfire.wasm` (tools/build_web.sh), exports two scenarios into a temporary copy
of `web/` (a procedural landscape with a suggested ignition, and the checked-in Post Fire
replay fixture, offline), serves it on a free local port and drives it in headless Chromium:

* the page loads and the engine starts;
* the sim runs: Play advances the clock and the fire burns area;
* a scenario switch racing a bundle fetch ends on the newest pick, and the render loop
  survives Reset during a load (review findings B1, B2);
* a missing bundle shows an HTTP error the viewer recovers from (B6);
* scenario names are URL-encoded in fetches (N12);
* nothing logs a console error or throws, apart from the 404s the test asks for.

Needs Python Playwright with Chromium. It is not a project dependency; run it with uv:

    uv run --no-sync --with playwright python tools/web_smoke.py      # exits 0 on PASS
    uv run --no-sync --with playwright playwright install --only-shell chromium  # once, ~210 MB
    tools/check.sh --web                                              # the gate plus this

Options: --no-build (use the existing web/simfire.wasm), --url URL (test a running server
instead; it must serve the scenarios named below), --headed.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
FIXTURE = ROOT / "tests" / "data" / "replay_post_2024"
PROC = "smoke-procedural"  # exported procedural bundle with an ignition
MISSING = "does-not-exist"
ODD_NAME = "a b#c?d"  # never exported: only checks how the viewer builds its URLs


def export_scenarios(out: Path) -> None:
    from simfire import Scenario
    from simfire.cli import main as cli

    scn = Scenario.procedural(96, 96, seed=3)
    scn.name = PROC
    scn.export_web(out, ignition=(48, 48))
    # The replay fixture has its own landscape and weather, so this needs no network.
    rc = cli(["export-web", "--replay", str(FIXTURE), "--max-hours", "24", "--out", str(out)])
    if rc != 0:
        raise SystemExit(f"export-web --replay failed ({rc})")


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:
        pass


def serve(directory: Path) -> tuple[http.server.ThreadingHTTPServer, str]:
    handler = functools.partial(_QuietHandler, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/"


def pick(page, value: str) -> None:
    page.evaluate(
        "v => { const s = document.querySelector('#scenario');"
        " if (![...s.options].some(o => o.value === v)) s.add(new Option(v, v));"
        " s.value = v; s.dispatchEvent(new Event('change')); }",
        value,
    )


def loop_alive(page) -> bool:
    """The app's render loop clears `dirty`; a dead loop leaves it set."""
    page.evaluate("() => { simfire.dirty = true; }")
    page.wait_for_timeout(500)
    return page.evaluate("() => simfire.dirty === false")


def run_checks(url: str, headed: bool) -> bool:
    from playwright.sync_api import sync_playwright

    checks: dict[str, bool] = {}
    console_errors: list[str] = []
    page_errors: list[str] = []
    requests: list[str] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        checks[name] = bool(ok)
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}{f'  ({detail})' if detail != '' else ''}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not headed)
        page = browser.new_page()
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.on(
            "console",
            lambda m: (
                m.type == "error"
                and console_errors.append(f"{m.text} @ {m.location.get('url', '')}")
            ),
        )
        page.on("request", lambda r: requests.append(r.url))

        page.goto(url)
        page.wait_for_function("window.simfire && window.simfire.sim", timeout=60000)
        opts = page.eval_on_selector_all("#scenario option", "os => os.map(o => o.value)")
        check("page loads with exported scenarios", f"bundle:{PROC}" in opts, len(opts))
        replay = next((o for o in opts if o.startswith("bundle:post")), None)
        check("replay bundle listed", replay is not None)

        # The sim runs: the bundle's suggested ignition, then Play.
        pick(page, f"bundle:{PROC}")
        page.wait_for_function(
            "n => window.simfire.sim && window.simfire.meta?.name === n",
            arg=PROC,
            timeout=30000,
        )
        page.click("#play")
        page.wait_for_function("window.simfire.sim.stats().time > 30", timeout=30000)
        page.click("#play")
        stats = page.evaluate("() => simfire.sim.stats()")
        shown = page.text_content("#stat-area")
        check(
            "sim runs (clock advances, area burns)",
            stats["time"] > 30 and stats["areaHa"] > 0 and shown not in ("", "0"),
            f"{stats['time']:.0f} min, {stats['areaHa']:.1f} ha, shown {shown} ha",
        )

        if replay:
            # Pick the replay bundle, then another before it loads: the latter wins.
            pick(page, replay)
            pick(page, f"bundle:{PROC}")
            page.wait_for_timeout(3000)
            race = page.evaluate("() => ({replay: !!simfire.replay, name: simfire.meta?.name})")
            check(
                "switch during load ends on the newest pick",
                race == {"replay": False, "name": PROC},
                race,
            )

            # Reset while a bundle loads must not stop the render loop.
            pick(page, replay)
            page.evaluate("() => document.querySelector('#reset')?.click()")
            page.wait_for_function("window.simfire.sim && window.simfire.replay", timeout=60000)
            check("render loop survives Reset during a load", loop_alive(page))

        # A missing bundle shows an HTTP error, and a later valid pick still works.
        pick(page, f"bundle:{MISSING}")
        page.wait_for_function("!document.querySelector('#error').hidden", timeout=10000)
        err = page.text_content("#error") or ""
        check("missing bundle shows the HTTP error", "HTTP 404" in err, err.strip()[:80])
        pick(page, f"bundle:{PROC}")
        page.wait_for_function("n => window.simfire.meta?.name === n", arg=PROC, timeout=30000)
        recovered = loop_alive(page) and page.evaluate(
            "() => document.querySelector('#error').hidden"
        )
        check("viewer recovers after the error", recovered)

        # Scenario names are URL-encoded before they reach fetch().
        pick(page, f"bundle:{ODD_NAME}")
        page.wait_for_function("!document.querySelector('#error').hidden", timeout=10000)
        encoded = [r for r in requests if "/scenarios/a%20b%23c%3Fd.json" in r]
        raw = [r for r in requests if "/scenarios/a b" in r or "/scenarios/a%20b#" in r]
        check("scenario names are URL-encoded", encoded and not raw, encoded or raw)

        browser.close()

    # Only the two bundles the test asked for may 404.
    expected = ("/scenarios/" + MISSING + ".", "/scenarios/a%20b%23c%3Fd.")
    unexpected = [e for e in console_errors if not any(x in e for x in expected)]
    check("no console errors", not unexpected, unexpected[:5])
    check("no uncaught exceptions", not page_errors, page_errors[:5])
    return all(checks.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", help="test this running viewer instead of a temporary copy")
    ap.add_argument("--no-build", action="store_true", help="don't rebuild web/simfire.wasm")
    ap.add_argument("--headed", action="store_true", help="show the browser")
    args = ap.parse_args(argv)

    try:
        import playwright  # noqa: F401
    except ImportError:
        print(
            "web_smoke needs Playwright: uv run --no-sync --with playwright python "
            "tools/web_smoke.py",
            file=sys.stderr,
        )
        return 2

    if args.url:
        ok = run_checks(args.url, args.headed)
    else:
        if not args.no_build:
            subprocess.run([str(ROOT / "tools" / "build_web.sh")], check=True, cwd=ROOT)
        if not (WEB / "simfire.wasm").exists():
            print("web/simfire.wasm is missing: run tools/build_web.sh", file=sys.stderr)
            return 2
        with tempfile.TemporaryDirectory(prefix="simfire-web-smoke.") as tmp:
            site = Path(tmp) / "web"
            shutil.copytree(WEB, site, ignore=shutil.ignore_patterns("scenarios", "dist"))
            export_scenarios(site / "scenarios")
            httpd, url = serve(site)
            try:
                ok = run_checks(url, args.headed)
            finally:
                httpd.shutdown()
    print("RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
