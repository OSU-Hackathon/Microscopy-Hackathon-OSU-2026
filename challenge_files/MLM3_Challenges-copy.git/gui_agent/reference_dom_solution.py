"""Reference for checking the test bench only. NOT a valid solution: it reads the GUI's page (DOM) through the
bench's browser instead of looking at screenshots, which the challenge forbids. It shows that the bench, the
twins, the UI layouts (docked and floating panels) and the checks work, and gives the expected effect of each
function. It does not implement find_feature and maximize_focus.

    python -m mlm3.gui_agent gui_agent/reference_dom_solution.py [--level 2]
"""
import math
import re
from pathlib import Path

from PIL import Image

GROUP = {"TEM": {"magUp": "mag", "magDn": "mag", "fUp": "focus", "fDn": "focus", "fStd": "focus", "brUp": "illum",
                 "brDn": "illum", "valve": "beam", "beam": "beam", "acq": "camera", "stageGo": "stage", "stL": "stage",
                 "stR": "stage", "stU": "stage", "stD": "stage"},
         "SEM": {"magUp": "mag", "magDn": "mag", "magSet": "mag", "fUp": "focus", "fDn": "focus", "wdSet": "focus",
                 "gvOpen": "gun", "acq": "scan", "stageGo": "stage", "kvSet": "beam"}}


def _frame(screen):
    return screen._page.frames[1]                            # forbidden for solutions


def _menu(screen, item):
    f = _frame(screen)
    top = {"open": "View", "closeAll": "Window"}[item.split(":")[0]]
    t = f.locator("#uxMenu .ux-mtop", has_text=top)
    _reveal(screen, t)
    t.click()
    it = f.locator('#uxMenu [data-menu="%s"]' % item)
    _reveal(screen, it)
    it.click()
    screen.wait(0.3)


def _reveal(screen, loc):
    """Drag the window by its title bar so that loc is on the screen (the window is larger than the screen)."""
    bb = loc.bounding_box()
    if bb is None:
        return
    W, H = screen.size
    cx, cy = bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2
    if 20 < cx < W - 20 and 40 < cy < H - 20:
        return
    bar = screen._page.locator("#bar").bounding_box()          # the desktop's title bar (forbidden for solutions)
    x0, y0 = min(max(5, bar["x"]) + 60, W - 10), bar["y"] + 14
    dx, dy = W / 2 - cx, H / 2 - cy
    screen.drag(x0, y0, x0 + dx, max(5, y0 + dy))
    screen.wait(0.3)
    bb = loc.bounding_box()
    if bb and not (0 < bb["y"] + bb["height"] / 2 < H - 5 and 0 < bb["x"] + bb["width"] / 2 < W - 5):
        bar = screen._page.locator("#bar").bounding_box()      # still out of reach: maximise the window
        screen.double_click(min(max(5, bar["x"]) + 60, W - 10), bar["y"] + 14)
        screen.wait(0.5)
        loc.scroll_into_view_if_needed()


def _visible(screen, act, need=False):
    loc = _frame(screen).locator('[data-act="%s"]:visible' % act)
    if not loc.count() and need:
        raise RuntimeError("no visible control for %s" % act)
    return loc.first if loc.count() else None


def _act(screen, info, act, wait=0.4):
    """Press the first visible control of this action; open its panel from the View menu if it is not shown;
    close the floating panels when one covers it."""
    b = _visible(screen, act)
    if b is None:
        _menu(screen, "open:" + GROUP[info["instrument"]][act])
        b = _visible(screen, act, True)
    _reveal(screen, b)
    try:
        b.click(timeout=1500)
    except Exception:                                        # covered by a floating panel
        _menu(screen, "closeAll")
        b = _visible(screen, act)
        if b is None:
            _menu(screen, "open:" + GROUP[info["instrument"]][act])
            b = _visible(screen, act)
        _reveal(screen, b)
        b.click(timeout=3000)
    screen.wait(wait)
    return b


def _fill_and(screen, info, act, values):
    """Fill the inputs next to an action button (e.g. Stage X / Y, then Go)."""
    b = _visible(screen, act)
    if b is None:
        _menu(screen, "open:" + GROUP[info["instrument"]][act])
        b = _visible(screen, act, True)
    _reveal(screen, b)
    panel = b.locator("xpath=ancestor::*[contains(@class,'ux')][1]")
    try:
        for k, v in values.items():
            panel.locator('[data-in="%s"]' % k).fill(str(v), timeout=1500)
    except Exception:
        _menu(screen, "closeAll")
        return _fill_and(screen, info, act, values)
    _act(screen, info, act, wait=1.0)
    return True


VAL_GROUP = {"focus": "focus", "mag": "mag", "stage": "stage", "wd": "focus"}


def _val(screen, key, info=None):
    t = _frame(screen).locator('[data-val="%s"]' % key)
    txt = t.first.text_content() if t.count() else ""
    if not txt.strip() and info and key in VAL_GROUP:        # its panel is a closed floating window: open it
        _menu(screen, "open:" + VAL_GROUP[key])
        screen.wait(0.5)
        t = _frame(screen).locator('[data-val="%s"]' % key)
        txt = t.first.text_content() if t.count() else ""
    return txt


def _mag(screen, info=None):
    t = _val(screen, "mag", info).replace(",", "")
    v = float(re.findall(r"[\d.]+", t)[0])
    return v * (1e6 if "M" in t else 1e3 if "k" in t else 1)


def _stage_um(screen, info):
    t = _val(screen, "stage", info)
    if info["instrument"] == "SEM":
        x, y = (float(v) for v in re.findall(r"-?[\d.]+", t)[:2])
        return x * 1e3, y * 1e3
    m = re.findall(r"(-?[\d.]+)\s*(nm|µm|um)", t)
    return tuple(float(v) * (1e-3 if u == "nm" else 1) for v, u in m[:2])


def open_gun_valve(screen, info):
    if info["instrument"] == "TEM":
        for _ in range(3):                                   # the state shown follows the twin within ~1 s
            screen.wait(1.5)
            if _frame(screen).locator('[data-act="valve"].on').count():
                break
            _act(screen, info, "valve")
    else:
        _act(screen, info, "gvOpen")
    screen.wait(1.0)


def acquire_image(screen, info):
    screen.key("Escape")                                     # an image viewer left open would cover the controls
    _act(screen, info, "acq")
    screen.wait(8.0)
    screen.key("Escape")                                     # close the image viewer the TEM page opens


def change_magnification(screen, info, factor):
    if info["instrument"] == "TEM":
        steps = int(round(math.log(factor) / math.log(1.27)))
        for _ in range(abs(steps)):
            _act(screen, info, "magUp" if steps > 0 else "magDn")
    else:
        _fill_and(screen, info, "magSet", {"mag": round(_mag(screen, info) * factor)})
    screen.wait(1.0)


def change_beam_diameter(screen, info, factor):
    n = int(round(math.log(factor) / math.log(1.28)))
    for _ in range(abs(n)):
        _act(screen, info, "brUp" if n > 0 else "brDn")


def store_image(screen, info, folder):
    kv = float(re.findall(r"[\d.]+", _val(screen, "ht" if info["instrument"] == "TEM" else "kv"))[0])
    x, y = _stage_um(screen, info)
    p = Path(folder) / ("image_HT%gkV_X%.3fum_Y%.3fum.png" % (kv, x, y))
    Image.fromarray(screen.screenshot()).save(p)
    return str(p)


def _tem_mag_to(screen, info, target):
    for _ in range(40):
        cur = _mag(screen, info)
        if abs(cur / target - 1) < 0.02:
            return
        _act(screen, info, "magUp" if cur < target else "magDn")


def _focus_nm(screen, info=None):
    t = _val(screen, "focus", info)
    return float(re.findall(r"-?[\d.]+", t)[0]) * (1e3 if "µm" in t else 1)


def _tem_focus_by(screen, info, delta_nm):
    _tem_focus_to(screen, info, _focus_nm(screen, info) + delta_nm)


def _tem_focus_to(screen, info, target_nm):
    cur = _focus_nm(screen, info)
    # one press to learn the step, then the rest
    _act(screen, info, "fUp" if target_nm > cur else "fDn")
    new = _focus_nm(screen, info)
    step = abs(new - cur) or 1.0
    for _ in range(min(200, int(abs(target_nm - new) / step + 0.5))):
        _act(screen, info, "fUp" if target_nm > new else "fDn", wait=0.15)


def _tem_stage_to(screen, info, x, y):
    try:                                                     # the X / Y fields (opens the stage panel if needed)
        return _fill_and(screen, info, "stageGo", {"x": round(x, 3), "y": round(y, 3)})
    except Exception:
        pass
    for _ in range(60):                                      # arrows only (or the stage map)
        cx, cy = _stage_um(screen, info)
        if abs(cx - x) < 0.1 and abs(cy - y) < 0.1:
            return
        dx, dy = x - cx, y - cy
        if abs(dx) >= abs(dy):
            _act(screen, info, "stR" if dx > 0 else "stL", wait=0.2)
        else:
            _act(screen, info, "stU" if dy > 0 else "stD", wait=0.2)


def run_api_sequence(screen, info, calls):
    tem = info["instrument"] == "TEM"
    for c in calls:
        nums = [float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", c.split("(", 1)[-1] if "(" in c else c)]
        if "column_valves.open" in c or "CHAMBER_VALVE" in c:
            open_gun_valve(screen, info)
        elif "magnification.value" in c:
            _tem_mag_to(screen, info, float(c.split("=")[1]))
        elif "AP_MAG" in c:
            _fill_and(screen, info, "magSet", {"mag": int(float(re.findall(r'"([\d.]+)"', c)[0]))})
        elif "optics.defocus +=" in c:
            _tem_focus_by(screen, info, float(c.split("+=")[1]) * 1e9)
        elif "AP_WD" in c:
            _fill_and(screen, info, "wdSet", {"wd": round(float(c.split(",")[1].strip(" )")) * 1e3, 5)})
        elif "relative_move" in c:
            dx, dy = (float(v) * 1e6 for v in re.findall(r"=(-?[\d.e-]+)", c))
            x, y = _stage_um(screen, info)
            _tem_stage_to(screen, info, x + dx, y + dy)
        elif "MoveStage" in c:
            x, y = nums[0], nums[1]
            _fill_and(screen, info, "stageGo", {"x": round(x * 1e3, 5), "y": round(y * 1e3, 5)})
            screen.wait(2.0)
        elif "acquire_camera_image" in c or "Grab" in c:
            acquire_image(screen, info)
    screen.wait(1.0 if tem else 2.0)


def parse_gui(screen, info):
    """The DOM truth itself (what the scorer compares with): a perfect parse, for checking the bench only."""
    from mlm3 import gui_agent as ga

    class _B:                                                 # the parts of a Bench that gui_elements reads
        page = screen._page
        frame = staticmethod(lambda: screen._page.frames[1])
    _B.screen = screen
    return [dict(bbox=e["bbox"], type=e["type"], label=e["label"]) for e in ga.gui_elements(_B)]
