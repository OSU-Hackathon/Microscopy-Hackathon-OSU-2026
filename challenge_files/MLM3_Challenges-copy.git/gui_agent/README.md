# Challenge 3.12: Universal agent for GUI instrument control

ML in Microscopy Hackathon 3 (HU Berlin site) · Christoph Koch, Manish Kumar, Meng Zhao and the DT contributors

**Task.** Build an agent that operates a microscope through its graphical user interface only: from screenshots,
with the mouse and the keyboard, and with no API and no access to the page's DOM (Document Object Model: the
browser's tree of the page's elements, which the test uses as ground truth). It should handle all or most of the
tasks below on any of EDMORE's three twin GUIs.

| GUI | What it is |
|---|---|
| `tem300` | TEM twin, 300 kV profile |
| `tem200` | TEM twin, 200 kV profile |
| `sem` | SEM twin |

**UI layouts.** Both twin pages can be shown in several layouts, chosen with the pull-down "UI layout" in the page
header or with `?skin=` in the address:

- `twin`: the twin's own page.
- TEM: `jeol`, `hitachi`, `zeiss`, `tfs`. SEM: `zeiss`, `tescan`. These are vendor-like looks after the vendors'
  user manuals: the same controls in a different style and place, with a classic menu bar (File, View, Beam,
  Window, Help), docked control panels, toolbars, status bars, work-set tabs, flap-outs and pop-up panel lists. No
  model names appear.
- `random`: mixes the panels of the vendor-like looks. Each control group (status, beam/valve, mode,
  magnification, focus, illumination, stage, camera/scan) gets a random look, the groups a random order, the column
  a random side, and a status bar or toolbar may be added.

The functions behind all layouts are the same.

**Two levels.**

| Level | What the agent faces |
|---|---|
| 1 | Docked panels only. The window is larger than the screen and starts at a shifted position. |
| 2 | Floating control panels as well, as in the vendors' software. Some control groups are not docked but are floating windows. Some of these open at random places and cover other controls; the others must be opened from the menu bar (View > …) or a pop-up list. A floating window is moved by its title bar and closed with ×; the agent has to move or close the windows that hide the controls it needs. |

**The test uses `random`, with a new layout for every GUI and window placement.** You can practise on a fixed layout
with `--layout jeol` (etc.), but the score is computed with `--layout random`, at level 1 and at level 2.

**Functions** (the names are fixed; `screen` is the bench's `Screen` and `info = {"instrument": "TEM" | "SEM", "level": 1 | 2}`):

| Function | What the test checks afterwards (through the twin's API) |
|---|---|
| `parse_gui(screen, info) -> list` | "parse and simplify": the controls on the screen, from screenshots. Run first, on the GUI as it starts; scored against the DOM, with partial credit (see below) |
| `open_gun_valve(screen, info)` | TEM: the column valves are open (the test closes them first). SEM: the gun (column chamber) valve is open. |
| `acquire_image(screen, info)` | one more image in the GUI's acquired-image gallery |
| `find_feature(screen, info)` | a particle (TEM) or a tin ball / particle (SEM) is in the field of view |
| `change_magnification(screen, info, factor)` | the magnification changed by `factor` (2, 3, 5 or 0.5) within ±30 % (the nearest steps) |
| `change_beam_diameter(screen, info, factor)` | TEM: the illuminated area changed by `factor` (2 or 0.5) within ±50 % |
| `maximize_focus(screen, info)` | after the test sets a defocus of 2 µm (TEM) or 40 µm (SEM): abs(defocus) < 300 nm (TEM) or 5 µm (SEM). Loop: change the focus, acquire, judge the contrast. |
| `store_image(screen, info, folder) -> path` | a PNG/TIFF in `folder` named `<anything>_HT<kV>kV_X<x>um_Y<y>um.<ext>`, with HT and stage position (µm, ±0.05) as the GUI shows them |
| `run_api_sequence(screen, info, calls)` | the state after a short list of 3–4 API calls (strings, see below) that the agent carries out in the GUI |

**API sequences.** `calls` is a short list in the vendor's API syntax, always ending with an acquisition. The
agent has to translate each call into GUI actions. The test then checks every target through the API:

- magnification: exact step (TEM) or within 5 % (SEM);
- TEM defocus change: within 100 nm;
- SEM working distance: within 10 µm;
- stage: within 0.15 µm (TEM) or 2 µm (SEM);
- valve state;
- one more image.

Examples:

```python
# TEM (AutoScript)
m.vacuum.column_valves.open()
m.optics.magnification.value = 92000
m.optics.defocus += -6.4e-07
m.specimen.stage.relative_move(StagePosition(x=1.2e-06, y=-6e-07))
m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
# SEM (SmartSEM)
sem.Set("DP_COLUMN_CHAMBER_VALVE", 1)
sem.Set("AP_MAG", "2274")
sem.Set("AP_WD", 0.005412)
sem.MoveStage(0.0650147, 0.0649861, 0.0415, 0, 0, 0)
sem.Grab(0, 0, 1024, 768, 0, "image.tif")
```

**Parse and simplify (`parse_gui`).** Before acting, an agent has to know what is on the screen. `parse_gui`
returns a structured list of the controls it sees, from screenshots alone, each

```python
{"bbox": [x0, y0, x1, y1],   # screen pixels of the visible part
 "type": "button",           # button, text_field, slider, checkbox, radio, dropdown, tab, menu_item, link,
                             # image (the live image, a spectrum), title_bar (window and floating panels)
 "label": "Acquire"}         # the text on it, or the label of a field; "" for an icon
```

The test compares the list with the DOM truth (`mlm3.gui_agent.gui_elements`: every control that is visible and
not covered, clipped to the screen):

- boxes are matched one to one by overlap (intersection over union ≥ 0.5);
- precision = matched / returned, recall = matched / true, F1 their harmonic mean;
- among the matched: type accuracy, and label accuracy (case and punctuation ignored, near matches accepted; the
  tooltip text counts too; icon-only controls are not counted);
- **score = F1 × (1 + type accuracy + label accuracy) / 3** (`mlm3.gui_agent.score_parse`).

It gives points to agents that see the screen right even when their actions do not work yet, and it shows where an
agent goes wrong. The parsed list is also useful on its own, e.g. as the input of a planner. For training data,
`gui_elements(bench)` gives the truth of any screen on the bench: vary the layout, its seed, the level and the
window placement.

**The screen.**

- The virtual screen is 1600 × 1000 px. Each GUI is a window of 1900 × 1250 px, larger than the screen.
- The window behaves like a desktop window: drag its title bar to move it (the title bar stays on the screen), or
  double-click the title bar (or press its middle button) to maximise it to the screen and to restore it.
- The test places the window at several positions, partly off-screen, so a solution cannot rely on fixed button
  positions. It has to find the controls, and move or maximise the window and scroll the page to reach them.

**Score.** The fraction of passed tasks per GUI, averaged over the three GUIs; a GUI that is not handled counts 0.
`parse_gui` counts as one task with its parse score (0 to 1) instead of pass or fail; the test also reports the
mean parse score on its own (`parse_score`).
Each GUI is tested in two (or more) window placements, each with its own random layout. Level 1 and level 2 are
scored separately.

```sh
python -m mlm3.gui_agent my_agent.py                         # the scored test, level 1: three twins, random layouts
python -m mlm3.gui_agent my_agent.py --level 2               # level 2: floating panels too
python -m mlm3.gui_agent my_agent.py --guis sem --show       # one GUI, with a visible browser
python -m mlm3.gui_agent my_agent.py --guis tem200 --layout hitachi   # practise on one layout
python -m mlm3.gui_agent my_agent.py --seed 7                # other random layouts and task arguments
```

## Example code: see the screen, move the mouse, click, drag

A solution gets the bench's `Screen` (a browser tab, 1600 × 1000 px, in which the twin's window sits). This is all
it may use:

```python
import numpy as np
from PIL import Image

def acquire_image(screen, info):
    img = screen.screenshot()                 # H x W x 3 uint8 (numpy), the whole virtual screen
    Image.fromarray(img).save("screen.png")   # e.g. to look at it, or to send it to a vision model
    screen.move(800, 500)                     # move the mouse (no button pressed)
    screen.click(812, 471)                    # press and release the left button at x, y (px on the screen)
    screen.click(812, 471, button="right")    # right button
    screen.double_click(400, 12)              # double click (here: the title bar: maximise / restore the window)
    screen.scroll(800, 600, dy=400)           # mouse wheel at x, y: scroll the page (dy > 0: down)
    screen.type("2274"); screen.key("Enter")  # keyboard: text into the focused field, then a key
    screen.wait(1.0)                          # let the GUI update

def drag_floating_panel(screen, x_title, y_title, x_to, y_to):
    # drag a floating panel (or the window) by its title bar: press, move in steps, release
    screen.drag(x_title, y_title, x_to, y_to)          # the same as the three lines below
    # screen.move(x_title, y_title); screen.mouse_down()
    # screen.move(x_to, y_to, steps=15); screen.mouse_up()

def draw_line(screen, x0, y0, x1, y1):
    # press the button, move, release: draws a line (e.g. a measurement) or drags a knob
    screen.move(x0, y0); screen.mouse_down(); screen.move(x1, y1, steps=20); screen.mouse_up()
```

Finding a control means finding it in the screenshot: template matching (OpenCV `cv2.matchTemplate`), OCR
(`pytesseract`, `easyocr`) of the button labels and read-outs, or a vision-language model that returns the
coordinates of "the magnification + button". After every action, take a new screenshot and check the effect.

The same calls work outside the bench, in your own browser with Playwright:

```python
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    page = p.chromium.launch(headless=False).new_page(viewport={"width": 1600, "height": 1000})
    page.goto("http://127.0.0.1:8780/twin?skin=random&float=1")       # the TEM twin page (or :8310/ for the SEM)
    png = page.screenshot()                                           # bytes of a PNG of the tab
    page.mouse.move(400, 300); page.mouse.down(); page.mouse.move(700, 450, steps=15); page.mouse.up()   # drag
    page.mouse.click(812, 471)
```

To drive a real desktop (the twin in a normal browser window, or a vendor's software), `pyautogui` (or
`mss` + `pynput`) offers the same: `pyautogui.screenshot()`, `moveTo`, `click`, `mouseDown`, `dragTo`, `mouseUp`.

## Files

- [example.ipynb](example.ipynb) puts the GUIs on the virtual screen in several layouts and at both levels, shows
  the `Screen` calls, and runs the test with the reference below.
- [reference_dom_solution.py](reference_dom_solution.py) checks the bench only. It reads the page's DOM (Document
  Object Model), which a solution must not do; its `parse_gui` returns the DOM truth itself (score 1); and shows the expected effect of each function, including moving the window and closing
  floating panels at level 2.
- `mlm3/gui_agent.py` holds the bench (`Bench`, `Screen`), the checks, the parse truth and score (`gui_elements`,
  `score_parse`) and the test routine.

To start the GUIs yourself with EDMORE:

- TEM twin, 300 kV profile (default): `python -m tem_twin3`.
- TEM twin, 200 kV profile: `python -m tem_twin3 --instrument talos_f200x --port 7525 --link-port 8778 --workbench-port 8781`.
- SEM twin: `python -m sem_twin`.

Add `--skin random` (or another layout) and `--floating` to the TEM twin, or `?skin=random&float=1` to the page
address. For the oversized window, add `--minsize 1900x1250` (TEM) or `?minsize=1900x1250` (SEM page address).

## Setting up

```sh
git clone https://github.com/christophys/MLM3_Challenges && cd MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE ../EDMORE      # or set $EDMORE
pip install -r requirements.txt
pip install ../EDMORE/vendor/talos-twin/wheels/*.whl         # AutoScript client for the TEM twin
playwright install chromium                                  # headless twin pages and the GUI bench
```

Everything runs on EDMORE's twins: the TEM twin with its multiscale specimens and free lens control, and the
GeminiSEM twin, all on EDMORE's main branch.
Start the TEM twin in the EDMORE app (TEM card → Open twin; AutoScript on port 7524), or without the app:
`python -m tem_twin3 --headless` in `EDMORE/vendor/talos-twin`. On a machine with 8 GB of memory, start it with
`TEM_TWIN_WAVE_CACHE=1`: an atomic-level frame needs 2-6 GB.
