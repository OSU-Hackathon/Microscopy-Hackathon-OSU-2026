"""
Challenge 3.12, universal agent for GUI instrument control: a test bench that puts the graphical user interfaces of
EDMORE's twins on a virtual screen. The agent sees them only as screenshots and acts with mouse and keyboard.

The three GUIs:

* ``tem300``: the TEM twin with a 300 kV profile.
* ``tem200``: the TEM twin with a 200 kV profile.
* ``sem``: the SEM twin page.

Both twin pages have selectable UI layouts: the twin's own page, vendor-like looks after the vendors' user manuals
(TEM: ``jeol``, ``hitachi``, ``zeiss``, ``tfs``; SEM: ``zeiss``, ``tescan``: the same controls in other styles and
places, with a classic menu bar, no model names) and ``random`` (their panels mixed). The test uses ``random`` with a
new seed for every GUI and window placement, so an agent cannot rely on one layout. ``--layout`` picks another one for
practice.

Two levels:

* level 1: all control panels are docked (in a column, bars and toolbars).
* level 2: some control panels are floating windows. Some open at random places over other controls, the others
  are opened from the menu bar (View > ...) or a pop-up list. They are moved by their title bar and closed with x;
  the agent has to move or close them to reach the controls they cover.

Each GUI is a window on a virtual screen of 1600 × 1000 px. The window is larger than the screen (1900 × 1250 px),
starts at a varying position, and can be moved by dragging its title bar (which stays on the screen), or maximised
to the screen and restored by double-clicking the title bar (or its middle button). Parts of it are therefore
off-screen, and the agent has to move or maximise the window (and scroll the page in it) to reach them.

The solution is a Python file with these functions. ``screen`` is a ``Screen``; ``info`` is
``{"instrument": "TEM" | "SEM"}`` and tells nothing about the layout.

    parse_gui(screen, info) -> list                # "parse and simplify": the controls on the screen, from a screenshot
    open_gun_valve(screen, info)                   # TEM: column valves; SEM: gun (column chamber) valve
    acquire_image(screen, info)                    # one camera / detector image with the GUI's acquire button
    find_feature(screen, info)                     # move the stage until a particle (TEM) / tin ball (SEM) is in view
    change_magnification(screen, info, factor)     # factor 2, 3 or 5 (or 1/2, 1/3, 1/5); nearest available step
    change_beam_diameter(screen, info, factor)     # TEM only: illuminated area x factor (brightness / intensity)
    maximize_focus(screen, info)                   # change focus, acquire, repeat until the contrast is highest
    store_image(screen, info, folder) -> str       # save the image as <folder>/<any>_HT<kV>kV_X<x_um>um_Y<y_um>um.<png|tif>
    run_api_sequence(screen, info, calls)          # carry out a short list of API calls (strings, see below) in the GUI

``parse_gui`` runs first, on the screen as the GUI starts, and returns the controls it sees, each
``{"bbox": [x0, y0, x1, y1], "type": ..., "label": ...}`` in screen pixels; type is one of ``ELEMENT_TYPES``.
It is scored against the DOM (Document Object Model: the browser's tree of the page's elements) with
``score_parse``: precision and recall of the boxes (intersection over union >= 0.5), type and label accuracy;
it earns partial credit even when the other tasks fail. ``gui_elements(bench)`` gives that truth for practice and
training data.

``run_api_sequence`` gets three to four calls in the vendor's API syntax (TEM: AutoScript, SEM: SmartSEM), e.g.

    m.vacuum.column_valves.open()
    m.optics.magnification.value = 92000
    m.optics.defocus += -6.4e-07
    m.specimen.stage.relative_move(StagePosition(x=1.2e-06, y=-6e-07))
    m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)

    sem.Set("DP_COLUMN_CHAMBER_VALVE", 1)
    sem.Set("AP_MAG", "2274")
    sem.Set("AP_WD", 0.005412)
    sem.MoveStage(0.06501, 0.06498)
    sem.Grab()

and must reach the same state by operating the GUI; the test checks the state through the API afterwards.

Screen: ``screenshot()`` (H × W × 3 uint8), ``click(x, y)``, ``double_click(x, y)``, ``drag(x0, y0, x1, y1)``,
``move(x, y)``, ``mouse_down()``, ``mouse_up()``, ``scroll(x, y, dx, dy)``, ``type(text)``, ``key(name)``
(Playwright key names), ``size`` and ``wait(seconds)``.
Nothing else: no DOM (Document Object Model, the page's element tree), no APIs. The test checks the result of each function through the twins' APIs.

    python -m mlm3.gui_agent solution.py [--guis tem300 tem200 sem] [--placements 2] [--layout random] [--level 1|2]

The test starts the twins itself: the TEM twins on ports 7524 / 7525, the SEM twin on 8300. EDMORE's twins are
started with --no-browser, and the test opens their pages.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import edmore

SCREEN = (1600, 1000)
WINDOW = (1900, 1250)
PLACEMENTS = [(40, 20), (-260, 60), (-120, 4)]                  # window top-left on the screen (parts off-screen; title bar on it)
TASKS = ["parse_gui", "open_gun_valve", "acquire_image", "find_feature", "change_magnification", "change_beam_diameter",
         "maximize_focus", "store_image", "run_api_sequence"]

GUIS = {
    "tem300": dict(kind="TEM", port=7524, link=8777, wb=8780, args=[]),
    "tem200": dict(kind="TEM", port=7525, link=8778, wb=8781, args=["--instrument", "talos_f200x"]),
    "sem": dict(kind="SEM", port=8300, page=8310),
}


# ---------------------------------------------------------------------------------------------- twins
def start_twins(guis, log=print):
    """Start the twins the GUIs need (no browser windows); returns the processes."""
    root = edmore.setup()
    procs = []
    for g in guis:
        c = GUIS[g]
        if c["kind"] == "TEM":
            cmd = [sys.executable, "-m", "tem_twin3", "--no-browser", "--port", str(c["port"]), "--link-port",
                   str(c["link"]), "--workbench-port", str(c["wb"])] + c["args"]
            cwd = root / "vendor" / "talos-twin"
        else:
            cmd = [sys.executable, "-m", "sem_twin", "--no-browser"]
            cwd = root / "vendor" / "sem-twin"
        log("starting %s: %s" % (g, " ".join(cmd[2:])))
        procs.append(subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      env=dict(os.environ, TEM_TWIN_WAVE_CACHE=os.environ.get("TEM_TWIN_WAVE_CACHE", "1"))))
    time.sleep(25)
    return procs


MAX_TEM_MAG = 250_000          # API-sequence targets stay below the twin's atomic level (several GB of memory)
LAYOUTS = {"TEM": ["twin", "jeol", "hitachi", "zeiss", "tfs", "random"], "SEM": ["twin", "zeiss", "tescan", "random"]}


def gui_url(g, layout="random", layout_seed=0, level=1):
    """Address of a GUI. layout: one of LAYOUTS[kind] (a layout the page does not have: random); level 2: floating panels."""
    c = GUIS[g]
    if layout not in LAYOUTS[c["kind"]]:
        layout = "random"
    q = "minsize=%dx%d&skin=%s&seed=%d%s" % (WINDOW[0], WINDOW[1], layout, layout_seed, "&float=1" if level >= 2 else "")
    if c["kind"] == "TEM":
        return "http://127.0.0.1:%d/twin?link=%d&%s" % (c["wb"], c["link"], q)
    return "http://127.0.0.1:%d/?%s" % (c["page"], q)


def tem_client(port):
    from autoscript_tem_microscope_client import TemMicroscopeClient
    m = TemMicroscopeClient()
    with contextlib.redirect_stdout(io.StringIO()):
        m.connect("127.0.0.1", port)
    return m


def sem_client():
    edmore.setup()
    from sem_twin.client import Dispatch
    s = Dispatch("CZ.EMApiCtrl.1", port=GUIS["sem"]["port"])
    s.InitialiseRemoting()
    return s


# ---------------------------------------------------------------------------------------------- the screen
DESKTOP = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;width:100%%;height:100%%;overflow:hidden;background:#2c3e50;font:13px system-ui}
#win{position:absolute;left:%dpx;top:%dpx;width:%dpx;height:%dpx;box-shadow:0 6px 30px #000;background:#000}
#bar{height:28px;background:linear-gradient(#e8e8e8,#c8c8c8);color:#222;display:flex;align-items:center;padding:0 10px;
cursor:move;user-select:none}#bar b{flex:1}#bar span{width:12px;height:12px;border-radius:6px;margin-left:6px;background:#999}
iframe{border:0;width:100%%;height:calc(100%% - 28px);display:block}
#task{position:absolute;right:8px;bottom:6px;color:#9bb;font-size:12px}</style></head><body>
<div id="win"><div id="bar"><b>%s</b><span title="minimise"></span><span id="max" title="maximise / restore"></span><span title="close"></span></div><iframe src="%s"></iframe></div>
<div id="task"></div>
<script>(()=>{const w=document.getElementById('win'),b=document.getElementById('bar');let d=null,keep=null;
/* a desktop window: drag the title bar to move it (the title bar stays on the screen); double-click the title bar
   or press its middle button to maximise it to the screen and back */
function maxi(){if(keep){Object.assign(w.style,keep);keep=null}else{keep={left:w.style.left,top:w.style.top,width:w.style.width,height:w.style.height};
  Object.assign(w.style,{left:'0px',top:'0px',width:innerWidth+'px',height:innerHeight+'px'})}}
b.addEventListener('dblclick',maxi);document.getElementById('max').addEventListener('click',e=>{e.stopPropagation();maxi()});
b.addEventListener('mousedown',e=>{if(keep)return;d=[e.clientX-w.offsetLeft,e.clientY-w.offsetTop];document.querySelector('iframe').style.pointerEvents='none'});
addEventListener('mousemove',e=>{if(d){w.style.left=Math.max(-w.offsetWidth+80,Math.min(innerWidth-80,e.clientX-d[0]))+'px';w.style.top=Math.max(0,Math.min(innerHeight-28,e.clientY-d[1]))+'px'}});
addEventListener('mouseup',()=>{d=null;document.querySelector('iframe').style.pointerEvents=''});})();</script></body></html>"""


class _Desktop(BaseHTTPRequestHandler):
    html = b""

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(self.html)))
        self.end_headers()
        self.wfile.write(self.html)

    def log_message(self, *a):
        pass


class Screen:
    """What the agent may use: screenshots, mouse and keyboard on a 1600 x 1000 virtual screen."""

    def __init__(self, page):
        self._page = page
        self.size = SCREEN

    def screenshot(self):
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(self._page.screenshot())).convert("RGB"))

    def click(self, x, y, button="left"):
        self._page.mouse.click(float(x), float(y), button=button)

    def double_click(self, x, y):
        self._page.mouse.dblclick(float(x), float(y))

    def drag(self, x0, y0, x1, y1, steps=12):
        m = self._page.mouse
        m.move(float(x0), float(y0)); m.down(); m.move(float(x1), float(y1), steps=steps); m.up()

    def move(self, x, y, steps=1):
        self._page.mouse.move(float(x), float(y), steps=int(steps))

    def mouse_down(self, button="left"):
        self._page.mouse.down(button=button)

    def mouse_up(self, button="left"):
        self._page.mouse.up(button=button)

    def scroll(self, x, y, dx=0, dy=0):
        self._page.mouse.move(float(x), float(y))
        self._page.mouse.wheel(float(dx), float(dy))

    def type(self, text):
        self._page.keyboard.type(str(text))

    def key(self, name):
        self._page.keyboard.press(name)

    def wait(self, seconds):
        self._page.wait_for_timeout(float(seconds) * 1000)


class Bench:
    """One GUI in one window placement on the virtual screen (Playwright, headless by default)."""

    def __init__(self, gui, placement, headless=True, layout="random", layout_seed=0, level=1):
        from playwright.sync_api import sync_playwright
        self.gui, self.kind = gui, GUIS[gui]["kind"]
        title = {"tem300": "TEM twin (300 kV)", "tem200": "TEM twin (200 kV)", "sem": "SEM twin"}[gui]
        url = gui_url(gui, layout, layout_seed, level)
        _Desktop.html = (DESKTOP % (placement[0], placement[1], WINDOW[0], WINDOW[1], title, url)).encode()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Desktop)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(headless=headless)
        self.page = self.browser.new_page(viewport={"width": SCREEN[0], "height": SCREEN[1]})
        self.page.goto("http://127.0.0.1:%d/" % self.httpd.server_address[1])
        self.page.wait_for_timeout(12000)
        self.screen = Screen(self.page)

    def frame(self):                                         # the test's own view of the GUI (never the agent's)
        return self.page.frames[1]

    def close(self):
        self.browser.close(); self.pw.stop(); self.httpd.shutdown()


# ---------------------------------------------------------------------------------------------- checks
def _gallery(bench):
    try:
        return bench.frame().locator("#gallery > :not(.empty)").count()
    except Exception:
        return 0


class Checker:
    """State before a task and the check after it, through the twins' APIs (TEM AutoScript, SEM SmartSEM)."""

    def __init__(self, bench):
        self.b, self.kind = bench, bench.kind
        self.m = tem_client(GUIS[bench.gui]["port"]) if self.kind == "TEM" else None
        self.s = sem_client() if self.kind == "SEM" else None

    # ------------------------------------------------------------------ state
    def mag(self):
        return self.m.optics.magnification.value.nominal if self.m else float(self.s.Get("AP_MAG", 0)[1])

    def valve_open(self):
        if self.m:
            return str(self.m.vacuum.column_valves.state).lower() in ("open", "opened")
        return self.s.Get("DP_COLUMN_CHAMBER_VALVE", 0)[1] == "Open"

    def defocus_nm(self):
        if self.m:
            return float(json.loads(self.m.service.autoscript.server.configuration.get_value("twin.metrics"))["defocus_nm"])
        return float(self.s.TwinTruth()["defocus_m"]) * 1e9

    def beam_size(self):
        """Illuminated-area diameter (nm) as the twin page computes it (its screen read-out "… nm beam")."""
        t = self.b.frame().evaluate("() => document.body.innerText")
        mt = re.search(r"([\d.]+)\s*(nm|µm|mm) beam", t)
        if not mt:
            return float(self.m.optics.intensity)
        return float(mt.group(1)) * {"nm": 1, "µm": 1e3, "mm": 1e6}[mt.group(2)]

    def ht_kv(self):
        return float(self.m.optics.acceleration_voltage.value) / 1e3 if self.m else float(self.s.Get("AP_MANUALKV", 0)[1]) / 1e3

    def stage_um(self):
        if self.m:
            p = self.m.specimen.stage.position
            return p.x * 1e6, p.y * 1e6
        p = self.s.GetStagePosition()
        return p[1] * 1e6, p[2] * 1e6

    def feature_in_view(self):
        if self.m:
            from autoscript_tem_microscope_client.enumerations import CameraType
            self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.05)
            t = json.loads(self.m.service.autoscript.server.configuration.get_value("twin.mtruth"))
            objs = (t.get("last") or {}).get("objects") or {}
            return bool(objs.get("particles")) if isinstance(objs, dict) else bool(objs)
        from sem_twin import specimen as sp
        p = self.s.GetStagePosition()
        fw = float(self.s.Get("AP_WIDTH", 0)[1]) * 1e9
        c = (np.arange(48) - 23.5) / 48 * fw
        X, Y = np.meshgrid(p[1] * 1e9 + c, p[2] * 1e9 + c)
        _, mat = sp.evaluate(X, Y, fw / 48, self.s.TwinTruth().get("specimen_seed", 1))
        return len(np.unique(mat)) > 1

    # ------------------------------------------------------------------ set-ups and checks
    def setup(self, task):
        b = dict(mag=self.mag(), gallery=_gallery(self.b))
        if task == "open_gun_valve":
            if self.m:
                self.m.vacuum.column_valves.close()
            else:
                self.s.Set("DP_COLUMN_CHAMBER_VALVE", "Closed")
        elif task == "maximize_focus":
            if self.m:
                self.m.optics.focusing.tem.defocus = self.m.optics.focusing.tem.defocus + 2e-6
            else:
                self.s.Set("AP_WD", float(self.s.Get("AP_WD", 0)[1]) + 40e-6)
            b["defocus"] = abs(self.defocus_nm())
        elif task == "change_beam_diameter" and self.m:
            b["beam"] = self.beam_size()
        return b

    # ------------------------------------------------------------------ the API sequence (run_api_sequence)
    def tem_defocus(self):
        return float(self.m.optics.defocus)

    def sequence(self, rng):
        """3 to 4 calls in the vendor's API syntax and what they must reach; the state the GUI has to match."""
        exp, calls = [], []
        kinds = list(rng.permutation(["valve", "mag", "focus", "stage"]))[:int(rng.integers(2, 4))] + ["acquire"]
        if self.m:
            m = self.m
            from autoscript_tem_microscope_client.structures import StagePosition  # noqa: F401 (syntax of the calls)
            for k in kinds:
                if k == "valve":
                    m.vacuum.column_valves.close()
                    calls.append("m.vacuum.column_valves.open()"); exp.append(("valve", None))
                elif k == "mag":
                    vals = [v.nominal for v in m.optics.magnification.available_values]
                    i = min(range(len(vals)), key=lambda j: abs(vals[j] - m.optics.magnification.value.nominal))
                    top = max(k for k in range(len(vals)) if vals[k] <= max(MAX_TEM_MAG, vals[0]))
                    j = int(np.clip(i + int(rng.choice([-3, -2, 2, 3])), 0, top))
                    calls.append("m.optics.magnification.value = %d" % vals[j]); exp.append(("mag", vals[j]))
                elif k == "focus":
                    d = round(float(rng.choice([-1, 1])) * rng.uniform(300, 800), -1) * 1e-9
                    calls.append("m.optics.defocus += %.3g" % d); exp.append(("focus", self.tem_defocus() + d))
                elif k == "stage":
                    dx, dy = (round(float(rng.choice([-1, 1]) * rng.uniform(0.3, 1.5)), 1) * 1e-6 for _ in range(2))
                    calls.append("m.specimen.stage.relative_move(StagePosition(x=%.2g, y=%.2g))" % (dx, dy))
                    x, y = self.stage_um(); exp.append(("stage", (x + dx * 1e6, y + dy * 1e6)))
                else:
                    calls.append("m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)")
                    exp.append(("acquire", _gallery(self.b)))
        else:
            sm = self.s
            for k in kinds:
                if k == "valve":
                    sm.Set("DP_COLUMN_CHAMBER_VALVE", "Closed")
                    calls.append('sem.Set("DP_COLUMN_CHAMBER_VALVE", 1)'); exp.append(("valve", None))
                elif k == "mag":
                    v = round(self.mag() * float(rng.choice([0.5, 2, 4])))
                    calls.append('sem.Set("AP_MAG", "%d")' % v); exp.append(("mag", v))
                elif k == "focus":
                    wd = float(sm.Get("AP_WD", 0)[1]) + float(rng.choice([-1, 1])) * rng.uniform(0.05e-3, 0.2e-3)
                    calls.append('sem.Set("AP_WD", %.6f)' % wd); exp.append(("focus", wd))
                elif k == "stage":
                    p = sm.GetStagePosition()
                    x = round(p[1] + float(rng.choice([-1, 1])) * rng.uniform(5e-6, 40e-6), 7)
                    y = round(p[2] + float(rng.choice([-1, 1])) * rng.uniform(5e-6, 40e-6), 7)
                    calls.append("sem.MoveStage(%.7f, %.7f, %.6f, %g, %g, %g)" % (x, y, p[3], p[4], p[5], p[6]))
                    exp.append(("stage", (x * 1e6, y * 1e6)))
                else:
                    calls.append('sem.Grab(0, 0, 1024, 768, 0, "image.tif")'); exp.append(("acquire", _gallery(self.b)))
        return calls, exp

    def check_sequence(self, exp):
        notes, ok = [], True
        for k, v in exp:
            if k == "valve":
                good = self.valve_open(); notes.append("valve " + ("open" if good else "closed"))
            elif k == "mag":
                cur = self.mag(); good = abs(cur / v - 1) < (0.01 if self.m else 0.05); notes.append("mag %g (asked %g)" % (cur, v))
            elif k == "focus":
                if self.m:
                    cur = self.tem_defocus(); good = abs(cur - v) < 100e-9
                    notes.append("defocus %.0f nm (asked %.0f)" % (cur * 1e9, v * 1e9))
                else:
                    cur = float(self.s.Get("AP_WD", 0)[1]); good = abs(cur - v) < 10e-6; notes.append("WD %.4f mm (asked %.4f)" % (cur * 1e3, v * 1e3))
            elif k == "stage":
                x, y = self.stage_um(); tol = 0.15 if self.m else 2.0
                good = abs(x - v[0]) < tol and abs(y - v[1]) < tol
                notes.append("stage %.2f, %.2f um (asked %.2f, %.2f)" % (x, y, v[0], v[1]))
            else:
                n = _gallery(self.b); good = n > v; notes.append("images %d -> %d" % (v, n))
            ok = ok and good
        return ok, "; ".join(notes)

    def check(self, task, before, arg, result):
        if task == "run_api_sequence":
            return self.check_sequence(before["sequence"])
        if task == "open_gun_valve":
            return self.valve_open(), "valve open" if self.valve_open() else "valve still closed"
        if task == "acquire_image":
            n = _gallery(self.b)
            return n > before["gallery"], "gallery %d -> %d" % (before["gallery"], n)
        if task == "find_feature":
            ok = self.feature_in_view()
            return ok, "feature in view" if ok else "no feature in view"
        if task == "change_magnification":
            r = self.mag() / before["mag"]
            return abs(math.log(r / arg)) < math.log(1.3), "magnification x%.2f (asked x%.2f)" % (r, arg)
        if task == "change_beam_diameter":
            if not self.m:
                return None, "TEM only"
            r = self.beam_size() / before["beam"]
            return abs(math.log(r / arg)) < math.log(1.5), "beam size x%.2f (asked x%.2f)" % (r, arg)
        if task == "maximize_focus":
            d = abs(self.defocus_nm())
            lim = 300.0 if self.m else 5000.0
            return d < lim, "defocus %.0f -> %.0f nm (needed < %.0f)" % (before["defocus"], d, lim)
        if task == "store_image":
            p = Path(str(result or ""))
            mt = re.search(r"HT([\d.]+)kV_X(-?[\d.]+)um_Y(-?[\d.]+)um", p.name)
            if not p.is_file() or not mt:
                return False, "no file named ..._HT<kV>kV_X<x>um_Y<y>um: %s" % p.name
            kv, x, y = map(float, mt.groups())
            sx, sy = self.stage_um()
            ok = abs(kv - self.ht_kv()) < 0.5 and abs(x - sx) < 0.05 and abs(y - sy) < 0.05
            return ok, "%s (HT %.1f kV, stage %.3f, %.3f um)" % (p.name, self.ht_kv(), sx, sy)
        return False, "unknown task"


def prepare(checker):
    """A working start: TEM holder in, vacuum ready, beam on at a moderate magnification; SEM beam on, Vac OK."""
    if checker.m:
        m = checker.m
        cfg = m.service.autoscript.server.configuration
        cfg.get_value("twin.holder=in")
        t0 = time.time()
        while m.vacuum.state != "Ready" and time.time() - t0 < 180:
            time.sleep(2)
        cfg.get_value("twin.msample=Au_on_holey_carbon")
        m.vacuum.column_valves.open(); m.optics.unblank()
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: abs(math.log(v.nominal / 40000)))
    else:
        s = checker.s
        t0 = time.time()
        while s.Get("DP_VACUUM", 0)[1] != "Vac OK" and time.time() - t0 < 120:
            time.sleep(1)
        s.Execute("CMD_BEAM_ON")
        s.MoveStage(0.065, 0.065, 0.0415, 0.0, 0.0, 0.0)
        s.Set("AP_WD", 47.3248e-3 - 0.0415); s.Set("AP_MAG", 5000.0)


# ---------------------------------------------------------------------------------------------- parse and simplify
ELEMENT_TYPES = ("button", "text_field", "slider", "checkbox", "radio", "dropdown", "tab", "menu_item", "link",
                 "image", "title_bar")

_ELEMENTS_JS = r"""() => {
  const T = (el) => {
    const tag = el.tagName.toLowerCase(), r = (el.getAttribute("role") || "").toLowerCase(), ty = (el.type || "").toLowerCase();
    if (el.classList.contains("ux-ftitle")) return "title_bar";           // a floating panel's title bar (drag it)
    if (el.classList.contains("ux-mtop") || el.closest(".ux-mlist") || el.hasAttribute("data-menu")) return "menu_item";
    if (r === "tab") return "tab";
    if (r === "menuitem") return "menu_item";
    if (r === "checkbox" || r === "switch") return "checkbox";
    if (r === "combobox" || r === "listbox") return "dropdown";
    if (r === "slider") return "slider";
    if (tag === "select") return "dropdown";
    if (tag === "textarea") return "text_field";
    if (tag === "input") {
      if (ty === "range") return "slider";
      if (ty === "checkbox") return "checkbox";
      if (ty === "radio") return "radio";
      if (ty === "button" || ty === "submit" || ty === "reset") return "button";
      if (ty === "hidden" || ty === "file") return null;
      return "text_field";
    }
    if (tag === "button" || r === "button") return "button";
    if (tag === "a" && el.getAttribute("href")) return "link";
    if (tag === "canvas" || tag === "img" || r === "img") return "image";
    return null;
  };
  const clean = (t) => (t || "").replace(/\s+/g, " ").trim().slice(0, 80);
  const text = (el) => {                                                 // the text one can read on the screen
    if (el.classList.contains("ux-ftitle"))                              // without the panel's close button
      return clean([...el.childNodes].filter(n => n.tagName !== "BUTTON").map(n => n.textContent).join(" "));
    if (el.tagName === "INPUT" || el.tagName === "SELECT" || el.tagName === "TEXTAREA") {
      let t = "";
      if (el.id) { const l = document.querySelector('label[for="' + CSS.escape(el.id) + '"]'); if (l) t = l.innerText; }
      if (!t) { const l = el.closest("label"); if (l) t = l.innerText; }
      if (!t && el.tagName === "SELECT" && el.selectedIndex >= 0) t = el.options[el.selectedIndex].text;
      return clean(t || el.getAttribute("placeholder"));
    }
    if (el.tagName === "CANVAS" || el.tagName === "IMG") return "";
    return clean(el.innerText);
  };
  const name = (el, t) => clean(el.getAttribute("aria-label") || el.getAttribute("title") || el.getAttribute("alt") || t);
  const out = [];
  for (const el of document.querySelectorAll("button,input,select,textarea,a[href],canvas,img,[role],.ux-ftitle,.ux-mtop,[data-menu]")) {
    const type = T(el); if (!type) continue;
    const st = getComputedStyle(el);
    if (st.visibility === "hidden" || st.display === "none" || +st.opacity === 0) continue;
    const b = el.getBoundingClientRect();
    if (b.width < 3 || b.height < 3) continue;
    if (type === "image" && (b.width < 64 || b.height < 64)) continue;
    // visible in the frame's viewport and not covered: probe a few points
    const x0 = Math.max(b.left, 0), y0 = Math.max(b.top, 0), x1 = Math.min(b.right, innerWidth), y1 = Math.min(b.bottom, innerHeight);
    if (x1 - x0 < 3 || y1 - y0 < 3) continue;
    let seen = 0;
    for (const [fx, fy] of [[0.5, 0.5], [0.25, 0.5], [0.75, 0.5], [0.5, 0.25], [0.5, 0.75]]) {
      const h = document.elementFromPoint(x0 + fx * (x1 - x0), y0 + fy * (y1 - y0));
      if (h && (h === el || el.contains(h) || h.contains(el) && h.tagName === "LABEL")) seen++;
    }
    if (!seen) continue;
    const t = text(el);
    out.push({type, label: t, name: name(el, t), bbox: [b.left, b.top, b.right, b.bottom]});
  }
  return out;
}"""


def gui_elements(bench):
    """Ground truth of the parse task, from the DOM (Document Object Model, the page's element tree): the controls
    visible on the screen now, each {"bbox": [x0, y0, x1, y1] (screen px, clipped to the screen), "type": one of
    ELEMENT_TYPES, "label": the text on it (or the label of a field; "" for an icon), "name": its accessible name
    (tooltip)}. For practice and for collecting training data;
    the test computes it itself, never the agent."""
    page = bench.page
    W, H = bench.screen.size
    out = []
    fb = bench.frame().frame_element().bounding_box()          # the GUI's iframe on the screen
    for e in bench.frame().evaluate(_ELEMENTS_JS):
        x0, y0, x1, y1 = e["bbox"]
        x0, x1 = x0 + fb["x"], x1 + fb["x"]
        y0, y1 = y0 + fb["y"], y1 + fb["y"]
        c = [max(x0, fb["x"], 0), max(y0, fb["y"], 0), min(x1, fb["x"] + fb["width"], W), min(y1, fb["y"] + fb["height"], H)]
        if c[2] - c[0] < 3 or c[3] - c[1] < 3:
            continue
        out.append(dict(type=e["type"], label=e["label"], name=e["name"], bbox=[round(v, 1) for v in c]))
    # the desktop window: its title bar and its three buttons
    for sel, typ, lab in (("#bar", "title_bar", None), ("#bar span[title='minimise']", "button", "minimise"),
                          ("#max", "button", "maximise / restore"), ("#bar span[title='close']", "button", "close")):
        bb = page.locator(sel).bounding_box()
        if not bb:
            continue
        c = [max(bb["x"], 0), max(bb["y"], 0), min(bb["x"] + bb["width"], W), min(bb["y"] + bb["height"], H)]
        if c[2] - c[0] >= 3 and c[3] - c[1] >= 3:
            t = page.locator("#bar b").inner_text().strip() if lab is None else ""
            out.append(dict(type=typ, label=t, name=lab or t, bbox=[round(v, 1) for v in c]))
    return out


def _norm(t):
    return re.sub(r"[^a-z0-9µ°%.+-]+", " ", str(t or "").lower()).strip()


def _label_ok(pred, true):
    """True / False against the visible text (or the accessible name, which counts too); None: no visible text, so
    the label is not scored (an icon-only button)."""
    import difflib
    if not _norm(true.get("label")):
        return None
    a = _norm(pred)
    for b in {_norm(true.get("label")), _norm(true.get("name"))} - {""}:
        if a == b or (len(a) >= 3 and (a in b or b in a)) or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8:
            return True
    return False


def score_parse(pred, truth, iou_min=0.5):
    """Compare a parsed element list with the DOM truth. Elements are matched one to one by bounding-box overlap
    (intersection over union >= iou_min, best total overlap). precision = matched / predicted, recall = matched /
    true, F1 = their harmonic mean; among matched elements, type accuracy and label accuracy (against the visible
    text or the accessible name; case and punctuation ignored, near matches accepted; elements without visible
    text, such as icon buttons, are not counted).
    score = F1 x (1 + type accuracy + label accuracy) / 3."""
    from scipy.optimize import linear_sum_assignment
    P = [p for p in (pred or []) if isinstance(p, dict) and len(p.get("bbox", [])) == 4]
    if not P or not truth:
        return dict(precision=0.0, recall=0.0, f1=0.0, type_acc=0.0, label_acc=0.0, n_pred=len(P), n_true=len(truth),
                    score=0.0)
    A = np.array([p["bbox"] for p in P], float)
    B = np.array([t["bbox"] for t in truth], float)
    ix = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda X: np.clip(X[:, 2] - X[:, 0], 0, None) * np.clip(X[:, 3] - X[:, 1], 0, None)
    iou = inter / (area(A)[:, None] + area(B)[None, :] - inter + 1e-9)
    r, c = linear_sum_assignment(-iou)
    pairs = [(i, j) for i, j in zip(r, c) if iou[i, j] >= iou_min]
    n = len(pairs)
    prec, rec = n / len(P), n / len(truth)
    f1 = 2 * prec * rec / (prec + rec) if n else 0.0
    types = [str(P[i].get("type", "")).lower() == truth[j]["type"] for i, j in pairs]
    labs = [x for x in (_label_ok(P[i].get("label", ""), truth[j]) for i, j in pairs) if x is not None]
    ta = float(np.mean(types)) if types else 0.0
    la = float(np.mean(labs)) if labs else 0.0
    return dict(precision=prec, recall=rec, f1=f1, type_acc=ta, label_acc=la, n_pred=len(P), n_true=len(truth),
                score=f1 * (1 + ta + la) / 3)


# ---------------------------------------------------------------------------------------------- the test
def in_thread(fn, *args, **kw):
    """Run fn in a worker thread: Playwright's sync API refuses to run inside Jupyter's event loop."""
    out = {}

    def work():
        try:
            out["r"] = fn(*args, **kw)
        except Exception as ex:                                  # re-raised in the caller
            out["e"] = ex
    t = threading.Thread(target=work)
    t.start(); t.join()
    if "e" in out:
        raise out["e"]
    return out["r"]


def load_solution(path):
    spec = importlib.util.spec_from_file_location("gui_solution", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def evaluate(sol, guis=None, n_placements=2, out="gui_agent_runs", start=True, headless=True, log=print, seed=2026,
             layout="random", level=1):
    """Run the solution on every GUI and window placement. ``layout``: UI layout of the pages (the score uses
    ``random``, a new mix for every GUI and placement); ``level`` 2: floating control panels."""
    guis = guis or list(GUIS)
    procs = start_twins(guis, log) if start else []
    rng = np.random.default_rng(seed)
    rows = []
    try:
        for g in guis:
            for k in range(n_placements):
                placement = PLACEMENTS[k % len(PLACEMENTS)]
                layout_seed = int(seed) * 100 + 10 * list(GUIS).index(g) + k
                bench = Bench(g, placement, headless, layout, layout_seed, level)
                chk = Checker(bench)
                prepare(chk)
                info = {"instrument": bench.kind, "level": int(level)}
                for task in TASKS:
                    if task == "change_beam_diameter" and bench.kind != "TEM":
                        continue
                    fn = getattr(sol, task, None)
                    if task == "parse_gui":                      # first, on the screen as the GUI starts
                        t0 = time.time(); res, err, m = None, None, None
                        if fn is None:
                            ok, note = False, "not implemented"
                        else:
                            try:
                                res = fn(bench.screen, info)
                            except Exception as ex:
                                err = repr(ex)
                            m = score_parse(res, gui_elements(bench))
                            ok = round(m["score"], 4)             # partial credit: a number in [0, 1]
                            note = "F1 %.2f (P %.2f, R %.2f), type %.2f, label %.2f" % (
                                m["f1"], m["precision"], m["recall"], m["type_acc"], m["label_acc"])
                        r = dict(gui=g, placement=list(placement), layout=layout, layout_seed=layout_seed, level=int(level),
                                 task=task, arg=None, ok=ok, note=note, error=err, parse=m, seconds=round(time.time() - t0, 1))
                        rows.append(r); log(json.dumps(r))
                        continue
                    arg = None
                    if task == "change_magnification":
                        arg = float(rng.choice([2, 3, 5, 0.5]))
                    if task == "change_beam_diameter":
                        arg = float(rng.choice([2, 0.5]))
                    before = chk.setup(task)
                    if task == "run_api_sequence":
                        arg, before["sequence"] = chk.sequence(rng)
                    t0 = time.time()
                    res, err = None, None
                    if fn is None:
                        ok, note = False, "not implemented"
                    else:
                        try:
                            if task == "store_image":
                                folder = Path(out) / g / ("placement%d" % k)
                                folder.mkdir(parents=True, exist_ok=True)
                                res = fn(bench.screen, info, str(folder))
                            elif arg is not None:
                                res = fn(bench.screen, info, arg)
                            else:
                                res = fn(bench.screen, info)
                        except Exception as ex:
                            err = repr(ex)
                        try:
                            ok, note = chk.check(task, before, arg, res)
                        except Exception as ex:                  # e.g. a twin that stopped: the task fails
                            ok, note = False, "check failed: %r" % ex
                    r = dict(gui=g, placement=list(placement), layout=layout, layout_seed=layout_seed, level=int(level), task=task, arg=arg, ok=ok, note=note, error=err,
                             seconds=round(time.time() - t0, 1))
                    rows.append(r)
                    log(json.dumps(r))
                bench.close()
    finally:
        for p in procs:
            p.terminate()
    scored = [r for r in rows if r["ok"] is not None]
    by_gui = {g: float(np.mean([float(r["ok"]) for r in scored if r["gui"] == g] or [0])) for g in guis}
    total = float(np.mean([by_gui.get(g, 0.0) for g in GUIS]))
    parse = [float(r["ok"]) for r in rows if r["task"] == "parse_gui"]
    return {"score": total, "parse_score": float(np.mean(parse)) if parse else 0.0, "level": int(level),
            "per_gui": by_gui, "runs": rows}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Test a challenge 3.12 GUI agent on the three twin GUIs.")
    ap.add_argument("solution")
    ap.add_argument("--guis", nargs="*", choices=list(GUIS))
    ap.add_argument("--placements", type=int, default=2, help="window placements per GUI")
    ap.add_argument("--out", default="gui_agent_runs")
    ap.add_argument("--no-start", action="store_true", help="the twins are already running")
    ap.add_argument("--show", action="store_true", help="show the browser (not headless)")
    ap.add_argument("--layout", choices=sorted(set(LAYOUTS["TEM"] + LAYOUTS["SEM"])), default="random",
                    help="UI layout of the pages (default random, as in the scoring; a layout a page lacks: random)")
    ap.add_argument("--level", type=int, choices=[1, 2], default=1, help="1: docked panels; 2: floating panels too")
    ap.add_argument("--seed", type=int, default=2026, help="seed of the task arguments and random layouts")
    a = ap.parse_args(argv)
    res = evaluate(load_solution(a.solution), a.guis, a.placements, a.out, not a.no_start, not a.show, seed=a.seed,
                   layout=a.layout, level=a.level)
    print("\nlevel %d score %.3f (parse %.3f)  %s" % (res["level"], res["score"], res["parse_score"], res["per_gui"]))
    Path(a.out).mkdir(exist_ok=True)
    Path(a.out, "result.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
