"""Editable end-term deck with a glass (frosted-card) look, simplified wording.

Usage: python glass_deck.py <figure_png_dir> <out.pptx>   (needs python-pptx, Pillow)
Figures: PNG versions of figures/*.pdf (pdftoppm -png -r 300 -singlefile) plus figures/routes/*.png.
"""
import os, sys
from PIL import Image, ImageDraw, ImageFilter
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from lxml import etree

FIG, OUT = sys.argv[1], sys.argv[2]
W, H = 13.333, 7.5
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BODY = RGBColor(0xDD, 0xDD, 0xDD)
MUTED = RGBColor(0x8C, 0x8C, 0x8C)
ACCENT = RGBColor(0xA3, 0xE6, 0x35)     # lime
ACCENT2 = RGBColor(0xFF, 0xFF, 0xFF)    # white
GOOD = RGBColor(0xA3, 0xE6, 0x35)
DARK = RGBColor(0x1A, 0x1F, 0x3A)
FONT, HFONT = "Calibri", "Calibri Light"


def make_background(path):
    """Near-black base, one soft lime glow and one faint white glow."""
    w, h = 1920, 1080
    img = Image.new("RGBA", (w, h), (8, 9, 8, 255))
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(glow)
    d.ellipse([-260, -320, 520, 420], fill=(163, 230, 53, 95))       # lime, top-left
    d.ellipse([1380, 640, 2200, 1400], fill=(255, 255, 255, 38))     # white haze, bottom-right
    d.ellipse([1500, -200, 2100, 300], fill=(163, 230, 53, 35))      # faint lime, top-right
    glow = glow.filter(ImageFilter.GaussianBlur(190))
    Image.alpha_composite(img, glow).convert("RGB").save(path, quality=92)


def _alpha(color_parent, val):
    clr = color_parent.find(qn("a:srgbClr"))
    a = etree.SubElement(clr, qn("a:alpha"))
    a.set("val", str(int(val * 1000)))


def glass(slide, x, y, w, h, alpha=8, border=22, radius=0.08, fill=WHITE):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    _alpha(shp.fill._xPr.find(qn("a:solidFill")), alpha)
    shp.line.color.rgb = WHITE; shp.line.width = Pt(1)
    _alpha(shp.line._get_or_add_ln().find(qn("a:solidFill")), border)
    shp.shadow.inherit = False
    shp.text_frame.text = ""
    return shp


def text(slide, x, y, w, h, paras, size=16, color=BODY, bold=False, font=FONT, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=6):
    """paras: list of str or (str, dict) or list of runs [(str, dict), ...]."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, p in enumerate(paras):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        par.alignment = align; par.space_after = Pt(spacing)
        runs = p if isinstance(p, list) else [p]
        for r in runs:
            s, o = (r, {}) if isinstance(r, str) else r
            run = par.add_run(); run.text = s
            f = run.font; f.name = o.get("font", font); f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold); f.color.rgb = o.get("color", color)
    return tb


def bullets(slide, x, y, w, h, items, size=19, color=BODY, dot=ACCENT, spacing=10):
    return text(slide, x, y, w, h, [[("●  ", {"color": dot, "size": size - 6})] +
                                    (it if isinstance(it, list) else [it]) for it in items],
                size=size, color=color, spacing=spacing)


def picture(slide, name, x, y, w, h, card=True, pad=0.15):
    path = os.path.join(FIG, name)
    iw, ih = Image.open(path).size
    if card:
        glass(slide, x, y, w, h, alpha=94, border=60, radius=0.05)
        x, y, w, h = x + pad, y + pad, w - 2 * pad, h - 2 * pad
    s = min(w / iw, h / ih); pw, ph = iw * s, ih * s
    slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BG = os.path.join(os.path.dirname(OUT) or ".", "_glass_bg.jpg")
make_background(BG)
COUNT = [0]


def new_slide(kicker=None, title=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.shapes.add_picture(BG, 0, 0, prs.slide_width, prs.slide_height)
    COUNT[0] += 1
    if title:
        text(s, 0.7, 0.42, 11, 0.35, [kicker.upper()], size=13, color=ACCENT, bold=True)
        text(s, 0.7, 0.72, 12, 0.8, [title], size=34, color=WHITE, font=HFONT)
        text(s, 11.6, 7.0, 1.0, 0.3, [str(COUNT[0])], size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    return s


def card(s, x, y, w, h, head, body, head_color=ACCENT, size=19):
    glass(s, x, y, w, h)
    text(s, x + 0.3, y + 0.25, w - 0.6, 0.45, [head], size=21, color=head_color, bold=True)
    if isinstance(body, list):
        bullets(s, x + 0.3, y + 0.85, w - 0.6, h - 1.0, body, size=size, spacing=9)
    else:
        text(s, x + 0.3, y + 0.85, w - 0.6, h - 1.0, [body], size=size)


def stat(s, x, y, w, h, big, small, color=GOOD):
    glass(s, x, y, w, h)
    text(s, x + 0.2, y + 0.2, w - 0.4, 0.8, [big], size=38, color=color, bold=True, align=PP_ALIGN.CENTER)
    text(s, x + 0.2, y + 1.05, w - 0.4, h - 1.2, [small], size=14, color=BODY, align=PP_ALIGN.CENTER)


# 1 Title -----------------------------------------------------------------
s = new_slide()
glass(s, 1.2, 1.5, 10.9, 3.4, alpha=12, radius=0.06)
text(s, 1.6, 1.85, 10.1, 0.4, ["B.TECH PROJECT  ·  END-TERM EVALUATION"], size=14, color=ACCENT, bold=True)
text(s, 1.6, 2.3, 10.4, 0.9, ["Learning When and Where to Charge"], size=42, color=WHITE, font=HFONT)
text(s, 1.6, 3.45, 10.1, 1.2, ["Deep reinforcement learning for electric delivery vans under hourly electricity prices"],
     size=22, color=BODY)
text(s, 1.2, 5.4, 10.9, 0.5, [[("Chaitanya Saagar", {"bold": True, "color": WHITE}), ("   (2301CS77)", {})]], size=22)
text(s, 1.2, 5.95, 10.9, 0.8, ["Supervisor: Prof. Arijit Mondal  ·  Dept. of Computer Science & Engineering, IIT Patna  ·  December 2026"],
     size=15, color=MUTED)

# 2 Outline ---------------------------------------------------------------
s = new_slide("Contents", "Outline")
items = ["Problem description", "Motivation & background", "Contributions", "Literature survey", "Methodology",
         "Dataset", "Results", "Analysis", "Data & code", "Limitations", "Conclusion", "Future work"]
for i, it in enumerate(items):
    col, row = i // 6, i % 6
    x, y = 0.7 + col * 6.1, 1.75 + row * 0.82
    glass(s, x, y, 5.8, 0.66, alpha=10)
    text(s, x + 0.25, y + 0.14, 0.6, 0.4, [f"{i + 1:02d}"], size=18, color=ACCENT, bold=True)
    text(s, x + 0.95, y + 0.14, 4.6, 0.4, [it], size=18, color=WHITE)

# 3 Problem ---------------------------------------------------------------
s = new_slide("01 · Problem", "One van, a fixed route, changing prices")
card(s, 0.7, 1.8, 3.8, 4.7, "The setting",
     ["An electric van visits customers in a given order and returns to the depot",
      "Station prices change every hour"])
card(s, 4.75, 1.8, 3.8, 4.7, "Each leg, it decides",
     ["Go straight to the next customer, or",
      "Stop at a station", "and how much to charge: just enough, 25, 50, 75 or 100%"])
card(s, 8.8, 1.8, 3.8, 4.7, "The goal",
     ["Lowest total cost: driving + electricity",
      "Arrive on time where customers have time windows",
      "Never run out of battery"], head_color=GOOD)

# 4 Motivation ------------------------------------------------------------
s = new_slide("02 · Motivation", "Why it matters")
glass(s, 0.7, 1.8, 6.2, 4.8)
bullets(s, 1.0, 2.1, 5.7, 3.0, [
    "Delivery fleets are going electric: charging becomes part of daily planning",
    "Electricity can cost 4–6× more at peak hours",
    "So when you charge matters as much as where",
    "Exact search is too slow; simple rules waste money"], size=17)
glass(s, 1.0, 5.05, 5.6, 1.3, alpha=12, border=45)
text(s, 1.25, 5.2, 5.1, 1.1, [[("Question:  ", {"bold": True, "color": ACCENT}),
                               ("can a learned policy plan charging almost as well as the best possible plan, instantly, even on new maps?", {})]], size=16)
picture(s, "station_prices.png", 7.2, 1.8, 5.4, 4.8)

# 5 Contributions ---------------------------------------------------------
s = new_slide("03 · Contributions", "What this project delivers")
contrib = [("RL engine", "Simulator with partial charging, time windows and a safety rule that never strands the van"),
           ("Exact solver", "Finds the true best plan; Rust version ~100× faster (30 stops in ~4 s)"),
           ("One model, any map", "Works for 1–12 stations it has never seen; 10.2% from the best plan on short routes"),
           ("Realistic city", "Load-aware energy, slower fast-charging near full, real units; within 1% of the best plan"),
           ("Fair testing", "Separate train / validation / test routes, several seeds, controlled comparisons")]
for i, (h_, b_) in enumerate(contrib):
    x = 0.7 + i * 2.43
    glass(s, x, 1.8, 2.25, 4.8)
    text(s, x + 0.2, 2.0, 1.9, 0.6, [f"{i + 1}"], size=34, color=ACCENT, bold=True)
    text(s, x + 0.2, 2.8, 1.9, 0.9, [h_], size=18, color=WHITE, bold=True)
    text(s, x + 0.2, 3.7, 1.9, 2.8, [b_], size=17)

# 6 Literature ------------------------------------------------------------
s = new_slide("04 · Literature", "Related work")
rows = [("Schneider et al. 2014", "EV routing with time windows and charging stops", "Problem setting"),
        ("Keskin & Çatay 2016; Montoya et al. 2017", "Partial and non-linear charging", "Charge levels, charging curve"),
        ("Nazari 2018; Kool 2019; Lin 2022", "Reinforcement learning for routing", "Learned policies"),
        ("Schulman 2017; Huang & Ontañón 2022", "PPO and blocking invalid actions", "Training method"),
        ("Zaheer et al. 2017", "Deep Sets: order-free networks", "One network for all stations")]
glass(s, 0.7, 1.75, 11.9, 4.1)
for j, hd in enumerate(["Work", "Idea", "What we use"]):
    text(s, [1.0, 5.0, 9.2][j], 1.95, 4, 0.4, [hd], size=15, color=ACCENT, bold=True)
for i, r in enumerate(rows):
    y = 2.45 + i * 0.66
    for j, c in enumerate(r):
        text(s, [1.0, 5.0, 9.2][j], y, [3.9, 4.1, 3.3][j], 0.6, [c], size=15, color=WHITE if j == 0 else BODY)
glass(s, 0.7, 6.0, 11.9, 0.75, alpha=12, border=45)
text(s, 1.0, 6.15, 11.4, 0.5, [[("Gap: ", {"bold": True, "color": ACCENT}),
                                ("most work optimises the visiting order with fixed prices. We plan charging under hourly prices, against the true optimum.", {})]], size=15)

# 7 Methodology: evolution -------------------------------------------------
s = new_slide("05 · Methodology", "How the project evolved")
steps = [("Brute force", "toy world"), ("Rule-based", "smart heuristic"), ("v1", "full charges"),
         ("v2–v5", "partial charging"), ("v6", "any map"), ("v7", "city physics"), ("v8", "traffic")]
for i, (a, b) in enumerate(steps):
    x = 0.7 + i * 1.72
    glass(s, x, 1.9, 1.5, 1.3, alpha=16 if i < 6 else 10)
    text(s, x, 2.1, 1.5, 0.5, [a], size=18, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    text(s, x, 2.6, 1.5, 0.5, [b], size=13, color=MUTED, align=PP_ALIGN.CENTER)
    if i < 6:
        text(s, x + 1.47, 2.3, 0.3, 0.4, ["›"], size=24, color=ACCENT, align=PP_ALIGN.CENTER)
card(s, 0.7, 3.65, 5.8, 2.9, "Phase 1 (mid-term)",
     "Brute force proved the idea on a toy world. A rule-based planner came within 8% of it, and was 33% cheaper than greedy charging.")
card(s, 6.8, 3.65, 5.8, 2.9, "Key decision",
     "The customer order is fixed and given; the agent only decides charging. This matches real fleets and lets us compute the true optimum.")

# 8 Phase 1 -----------------------------------------------------------------
s = new_slide("05 · Methodology", "Phase 1: brute force and a smart rule")
picture(s, "phase1_toy.png", 0.7, 1.8, 6.0, 4.8)
glass(s, 7.0, 1.8, 5.6, 4.8)
bullets(s, 7.3, 2.15, 5.0, 4.3, [
    "Toy world: 5 customers, 4 stations; every option tried in 5 s",
    [("Smart rule: ", {"bold": True, "color": WHITE}), ("$18.48 vs best $17.10 (+8%); greedy $42.69", {})],
    "Just 6 customers + 5 stations = 62 million paths",
    [("So we need a learned policy", {"bold": True, "color": GOOD})]])

# 9 MDP ---------------------------------------------------------------------
s = new_slide("05 · Methodology", "How the agent works")
card(s, 0.7, 1.8, 2.85, 4.7, "Step", "One decision per leg: depot → customers → depot")
card(s, 3.75, 1.8, 2.85, 4.7, "Choices", "Go direct, or pick a station and a charge level")
card(s, 6.8, 1.8, 2.85, 4.7, "Reward", "Minus the cost of each leg. Highest reward = cheapest route")
card(s, 9.85, 1.8, 2.75, 4.7, "What it sees",
     ["Battery and time", "Prices now and later", "Detour to each station", "Deadlines"], size=18)

# 10 Safety ------------------------------------------------------------------
s = new_slide("05 · Methodology", "Built-in safety and a true benchmark")
card(s, 0.7, 1.8, 3.8, 4.7, "Never runs flat",
     "Before the trip, compute the least battery needed at every stop. Moves that go below it are blocked.", head_color=GOOD)
card(s, 4.75, 1.8, 3.8, 4.7, "No wasted energy",
     "Never charge more than the rest of the route can use: leftover energy is wasted money.")
card(s, 8.8, 1.8, 3.8, 4.7, "Exact solver",
     "Branch-and-bound search finds the cheapest plan. The Rust version gives identical answers, ~100× faster.")

# 11 v6 ---------------------------------------------------------------------
s = new_slide("05 · Methodology", "v6: one network for every station")
glass(s, 0.7, 1.8, 6.4, 4.8)
bullets(s, 1.0, 2.15, 5.8, 4.3, [
    "Older models had one fixed slot per station, so they only worked on one map",
    "v6 reads each station with the same small network and combines the results",
    "Station order does not matter; empty slots are ignored",
    [("Works on maps with 1–12 stations, never seen in training", {"bold": True, "color": WHITE})]])
for i, (v, g) in enumerate([("v2", "21.3%"), ("v5", "16.0%"), ("v6", "10.2%")]):
    y = 1.8 + i * 1.65
    glass(s, 7.4, y, 5.2, 1.45)
    text(s, 7.7, y + 0.4, 1.5, 0.6, [v], size=26, color=WHITE, bold=True)
    text(s, 9.3, y + 0.25, 3.1, 0.6, [g], size=32, color=GOOD if v == "v6" else BODY, bold=True, align=PP_ALIGN.RIGHT)
    text(s, 9.3, y + 0.9, 3.1, 0.4, ["above best plan, short routes"], size=12, color=MUTED, align=PP_ALIGN.RIGHT)

# 12 Realism ----------------------------------------------------------------
s = new_slide("05 · Methodology", "Making it realistic: physics and traffic")
card(s, 0.7, 1.8, 5.8, 4.8, "City physics (v7)",
     ["40 kWh van, 50 kW chargers, 24 km city", "Heavier load uses more energy",
      "Charging slows down above 80%", "6 minutes at every customer"])
card(s, 6.8, 1.8, 5.8, 4.8, "Traffic (v8)",
     ["Travel times change every 15 minutes, over several days",
      "Synthetic rush hours for training; New Delhi road network (SUMO) in progress",
      "Optional price on driver time, given to the model as an input"])

# 13 Training & data ---------------------------------------------------------
s = new_slide("06 · Dataset & training", "Data and training")
card(s, 0.7, 1.8, 5.8, 4.8, "Data",
     ["All maps generated by the code: seeded and reproducible", "15–40 customers, up to 12 stations",
      "Hourly prices $0.06–0.40 per kWh", "Train, validation and test routes never overlap",
      "Every test route solved to the true optimum"])
card(s, 6.8, 1.8, 5.8, 4.8, "Training",
     ["PPO with unsafe moves blocked", "Curriculum: short routes first, then longer",
      "Time windows on half the routes", "AWS spot machines: 8 models in 16 min for ~$0.60",
      "Plans a 30-stop route in 14 ms"])

# 14 Results: gaps ------------------------------------------------------------
s = new_slide("07 · Results", "How close to the best plan?")
picture(s, "gap_test_sets.png", 0.7, 1.7, 8.4, 4.95)
stat(s, 9.4, 1.7, 3.2, 2.35, "10.2%", "v6 above the best plan on short routes")
stat(s, 9.4, 4.3, 3.2, 2.35, "0", "battery failures", color=ACCENT)

# 15 Unseen maps -----------------------------------------------------------
s = new_slide("07 · Results", "Maps the model has never seen")
picture(s, "unseen_stations.png", 0.7, 1.75, 6.6, 4.85)
glass(s, 7.6, 1.75, 5.0, 4.85)
bullets(s, 7.9, 2.1, 4.4, 4.3, [
    "Trained on one 6-station map",
    [("Stays 11–19% from the best plan on 4–12 stations", {"bold": True, "color": WHITE})],
    "Best rule-based method: 35–50%",
    "The older v5 cannot run on these maps at all"])

# 16 One route --------------------------------------------------------------
s = new_slide("07 · Results", "One route, three plans")
for i, (img, lab, cost, col) in enumerate([("optimal_exact.png", "Best plan", "$18.25", GOOD),
                                          ("ppo_agent.png", "Our agent (v6)", "$22.05", ACCENT),
                                          ("smart_rule_based.png", "Smart rule", "$23.83", ACCENT2)]):
    x = 0.7 + i * 4.05
    picture(s, img, x, 1.7, 3.8, 3.8)
    text(s, x, 5.65, 3.8, 0.4, [lab], size=17, color=WHITE, align=PP_ALIGN.CENTER)
    text(s, x, 6.05, 3.8, 0.5, [cost], size=24, color=col, bold=True, align=PP_ALIGN.CENTER)

# 17 City v7 ----------------------------------------------------------------
s = new_slide("07 · Results", "Realistic city routes (v7)")
picture(s, "city_v7.png", 0.7, 1.7, 11.9, 3.2)
stat(s, 0.7, 5.1, 3.8, 1.65, "0.9%", "v7 above the best plan (400 km routes)")
stat(s, 4.75, 5.1, 3.8, 1.65, "7.0%", "on the part charging can change", color=ACCENT)
stat(s, 8.8, 5.1, 3.8, 1.65, "75.6%", "smart rule on the same part", color=ACCENT2)

# 18 Windows, traffic, density -----------------------------------------------
s = new_slide("07 · Results", "Delivery windows, traffic and map density")
card(s, 0.7, 1.75, 5.6, 4.9, "Windows and traffic",
     [[("1.2%", {"bold": True, "color": GOOD}), (" from best with one-day delivery windows (was 2.2%)", {})],
      [("3.2%", {"bold": True, "color": GOOD}), (" in rush-hour traffic, without traffic training", {})],
      "Smart rule: 15–21%", "Tests with a price on time are rerunning"])
glass(s, 6.6, 1.75, 6.0, 4.9)
text(s, 6.9, 2.0, 5.4, 0.45, ["Map density: agent / rule"], size=19, color=ACCENT, bold=True)
tbl = [["Map width", "3 stations", "6", "12"], ["16 km", "0 / 0%", "0 / 0%", "0 / 0%"],
       ["24 km", "0.8 / 3.2%", "0.3 / 3.6%", "0.4 / 3.7%"], ["36 km", "2.0 / 10.3%", "1.7 / 10.2%", "1.1 / 8.7%"]]
for i, r in enumerate(tbl):
    for j, c in enumerate(r):
        text(s, 6.9 + [0, 1.45, 2.85, 4.15][j], 2.7 + i * 0.6, 1.4, 0.5, [c], size=15,
             color=MUTED if i == 0 else (WHITE if j == 0 else BODY), bold=(i == 0))
text(s, 6.9, 5.3, 5.4, 1.2, ["Dense cities need no charging. As stops spread out, the agent stays within 2%; the rule drifts to 10%."],
     size=15)

# 19 Analysis ---------------------------------------------------------------
s = new_slide("08 · Analysis", "What we learned")
an = [("Design beats training time", "Twice the training did not help v5; the new design did"),
      ("Seeing ahead pays", "Knowing where energy is cheap later, and not overbuying, drives the gain"),
      ("Remaining gap", "Long routes with windows: 27–29%, the agent's arrival estimates are rough"),
      ("Safe by design", "No method that follows the safety rule ever ran out of battery")]
for i, (h_, b_) in enumerate(an):
    x, y = 0.7 + (i % 2) * 6.1, 1.8 + (i // 2) * 2.45
    card(s, x, y, 5.8, 2.25, h_, b_)

# 20 Data & code ------------------------------------------------------------
s = new_slide("09 · Availability", "Data and code")
card(s, 0.7, 1.8, 5.8, 4.6, "Repository (private)",
     ["Access on request for evaluators", "README: setup, training, evaluation", "PLAN.md: every results table",
      "cloud/README: running on AWS"])
card(s, 6.8, 1.8, 5.8, 4.6, "Reproducible",
     ["Maps from a seeded generator", "Trained models with their settings and logs", "96 automated tests"])

# 21 Limitations ------------------------------------------------------------
s = new_slide("10 · Limitations", "Limitations")
glass(s, 0.7, 1.8, 11.9, 4.8)
bullets(s, 1.1, 2.2, 11.1, 4.2, [
    "Traffic is synthetic for now; New Delhi tables are being built",
    "Synthetic maps and prices, no real fleet data",
    "One van with a fixed visit order",
    "Still 27–29% from the best plan on long routes with time windows",
    "The van always starts fully charged"], size=20, spacing=14)

# 22 Conclusion -------------------------------------------------------------
s = new_slide("11 · Conclusion", "Conclusion")
stat(s, 0.7, 1.8, 2.8, 2.3, "~100×", "faster exact solver (Rust)", color=ACCENT)
stat(s, 3.73, 1.8, 2.8, 2.3, "10.2%", "v6 on short routes (rules: 35–51%)")
stat(s, 6.76, 1.8, 2.8, 2.3, "<1%", "v7 on 400 km city routes")
stat(s, 9.8, 1.8, 2.8, 2.3, "3.2%", "under rush-hour traffic", color=ACCENT2)
glass(s, 0.7, 4.4, 11.9, 2.2)
bullets(s, 1.0, 4.7, 11.3, 1.8, [
    "A complete system that plans where, when and how much an electric van should charge",
    "One model works on any map with up to 12 stations, without retraining"], size=18)

# 23 Future work ------------------------------------------------------------
s = new_slide("12 · Future work", "Next steps")
fw = [("Model", ["Faster training", "Close the long-route gap"]),
      ("Traffic", ["Finish New Delhi tables", "Train v8 on them", "Replay plans in SUMO"]),
      ("Evaluation", ["Density with traffic", "Cost-vs-time trade-off"]),
      ("Product", ["Interactive visualisation", "Cloud API and web front end"])]
for i, (h_, b_) in enumerate(fw):
    card(s, 0.7 + i * 3.03, 1.8, 2.8, 4.7, h_, b_)

# 24 References ---------------------------------------------------------------
s = new_slide("References", "References")
glass(s, 0.7, 1.7, 11.9, 5.05)
refs = ["Schneider, Stenger, Goeke. The electric vehicle-routing problem with time windows and recharging stations. Transportation Science, 2014.",
        "Keskin, Çatay. Partial recharge strategies for the EVRP with time windows. Transportation Research C, 2016.",
        "Montoya et al. The EVRP with nonlinear charging function. Transportation Research B, 2017.",
        "Nazari et al. Reinforcement learning for solving the vehicle routing problem. NeurIPS, 2018.",
        "Kool, van Hoof, Welling. Attention, learn to solve routing problems! ICLR, 2019.",
        "Lin, Ghaddar, Nathwani. Deep RL for the EVRP with time windows. IEEE T-ITS, 2022.",
        "Schulman et al. Proximal policy optimization algorithms. arXiv:1707.06347, 2017.",
        "Huang, Ontañón. A closer look at invalid action masking in policy gradient algorithms. FLAIRS, 2022.",
        "Zaheer et al. Deep Sets. NeurIPS, 2017."]
text(s, 1.0, 1.95, 11.3, 4.7, [[(f"[{i + 1}]  ", {"color": ACCENT, "bold": True}), (r, {})] for i, r in enumerate(refs)],
     size=13, spacing=6)

# 25 Thanks -------------------------------------------------------------------
s = new_slide()
glass(s, 3.2, 2.2, 6.9, 3.1, alpha=12)
text(s, 3.2, 2.7, 6.9, 1.2, ["Thank you"], size=60, color=WHITE, font=HFONT, align=PP_ALIGN.CENTER)
text(s, 3.2, 4.1, 6.9, 0.6, ["Questions?"], size=24, color=ACCENT, align=PP_ALIGN.CENTER)

# Helper line (small, on the slide) and speaker notes (presenter view only), one per slide.
HELP = [
    None,
    None,
    "Say: the order of customers is fixed; the only decision is where and how much to charge.",
    "Say: same kWh can cost 4–6× more at peak, so charging only when low is expensive.",
    "Say: engine + exact solver + one model for any map + realistic physics + fair tests.",
    "Say: others optimise the visiting order; we optimise charging under hourly prices.",
    "Say: each version fixed one weakness of the previous one.",
    "Say: brute force explodes (62 M paths at 6 customers), so a learned policy is needed.",
    "Say: reward = minus cost, so maximising reward is exactly minimising the bill.",
    "Say: the mask makes running flat impossible; the solver gives the true best cost.",
    "Say: same small network for every station, so it works on any map without retraining.",
    "Say: physics and traffic are switched off by default, so old results stay identical.",
    "Say: no external dataset; everything is generated from seeds and can be regenerated.",
    "Gap = (agent cost − best cost) / best cost. Lower is better; 0% = perfect.",
    "Say: trained on one map, still works on 4–12-station maps it never saw.",
    "Say: red triangles are the stations each method used on the same 8-customer route.",
    "Controllable part = cost minus the fixed driving distance, i.e. what charging can change.",
    "Say: windows training helped; traffic training did not help when time is free.",
    "Say: the design mattered more than more training time.",
    "Say: every number can be regenerated from the repo with fixed seeds.",
    "Say: biggest open item is real New Delhi traffic; remaining gap is on long routes with windows.",
    "Say: fast, safe, close to optimal, and works on new maps.",
    "Say: next is training on real New Delhi traffic and a simple web demo.",
    None,
    None,
]
NOTES = [
    "Introduce: electric delivery vans, hourly electricity prices, learn when and where to charge.",
    "Twelve sections as required. Spend most time on Methodology and Results.",
    "Fixed order is given by the operator (supervisor's reformulation). Charge levels: just enough, 25/50/75/100%.\n"
    "Objective = distance cost + charging cost (+ lateness penalty). Van always starts full.\n"
    "Q: Why fix the order? Real fleets plan the order separately; fixing it lets us compute the true optimum.",
    "Prices on sample map: $0.06–0.40 per kWh, change every hour.\n"
    "Q: Why not exact search? Fine offline, but too slow for instant answers on long routes; rules leave money on the table.",
    "Rust solver: same answers and same number of search nodes as Python; 1.2 M nodes/s vs 11 k.\n"
    "v6: 10.2% short routes vs v5 16.0%. v7: 0.9% on 400 km city routes.",
    "Deep Sets (Zaheer 2017) is the idea behind v6. PPO + invalid-action masking is the training method.\n"
    "Q: What is new? Charging plan under hourly prices with a fixed order, measured against a proven optimum.",
    "v1 full charges only -> v2 partial charging -> v3/v4 whole-route view -> clamp -> v5 warm start -> v6 one network for all stations -> v7 physics -> v8 traffic.",
    "Toy world: 5 customers, 4 stations; 557,400 paths, enumerated in 5 s.\n"
    "Smart rule: nearest-neighbour order, best station by detour + price, charge when price < 0.65× average, then 2-opt.",
    "Actions: 1 + stations × levels. Reward per leg = −(distance + charging + lateness), +50 at the end.\n"
    "Observation (all scaled to 0–1): battery, time, progress, next legs, per-station prices now/on arrival/next 4 h, detour, cheapest reachable price later, deadline slack.\n"
    "Q: Algorithm? MaskablePPO (sb3-contrib), lr 3e-4, 2048-step rollouts, 8 parallel envs.",
    "Mask: need[j] = least battery on reaching stop j that still finishes (computed backwards from the depot).\n"
    "Clamp: never charge more than the energy left for the route.\n"
    "Solver bound: cost so far + direct distance of the rest + missing energy × cheapest price; memo on (leg, battery, time).",
    "v5 had one input slot per station, so it only ran on its own 6-station map.\n"
    "v6 (Deep Sets): shared per-station network, results combined; order of stations does not matter (tested). Up to 12 stations.\n"
    "Q: Is the gain from more training? No — v5 with double training barely changes; v6 at v5's budget beats it.",
    "City: 40 kWh van, 0.22 kWh/km (+25% at 800 kg load), 50 kW charging tapering above 80%, 35 km/h, ±12 km city.\n"
    "Traffic: travel time per 15-min slot, several days, FIFO (leaving later never arrives earlier).\n"
    "λ = price on driver time ($/h), given to the model as an input. New Delhi network: OpenStreetMap + SUMO, 74 charging stations.",
    "Seeds: training 0–999,999; validation 4,000,000+; test 3,000,000+. Test: 100 short routes (4–12 customers), 50 long (25–30).\n"
    "Compute: AWS Graviton spot instances that shut themselves down.",
    "Optimum: $22.42 / $25.53 short (without / with windows), $82.10 / $91.30 long.\n"
    "v6: 10.2 / 20.8 / 21.4 / 28.7% vs v5 16.0 / 25.3 / 25.0 / 30.9%. Late at only 0.2% of windowed stops.",
    "Random 40-customer maps, routes of 15, 50 per point. More stations help every method (a cheap station is usually nearby).",
    "8-customer route on the sample map: best $18.25, v6 $22.05, smart rule $23.83, charge-when-forced $39.27.",
    "25–30-stop city routes, 50 test routes, all proven optimal.\n"
    "Control without physics inputs: 9.1%; v6 without retraining: 18.0%. Training at city scale does most of the work.",
    "v7w = v7 retrained with one-day delivery windows. Traffic: 50 routes of 20–25 stops, λ = 0.\n"
    "v8 (trained with traffic) got 5.8% at λ = 0; tests with λ > 0 are being rerun on AWS.\n"
    "Density: 30 routes of 15 stops per cell. Dense maps need no charging at all.",
    "Remaining gap: the agent estimates arrival times as if driving direct, so it cannot plan many charges ahead exactly.\n"
    "Safety: across all evaluations, no method following the mask ever ran out of battery.",
    "Repo is private; access on request. README (setup), PLAN.md (all tables), cloud/README (AWS). 96 automated tests.",
    "Q: Real data? Not yet — synthetic maps and prices; New Delhi traffic tables are being built.\n"
    "Q: Multiple vans? Not covered; one van, fixed order.",
    "Rules-based methods: 35–51% on the same test sets.",
    "Faster training: safety check already moved to Rust (~70× faster). Replay plans in SUMO to verify them.",
    "References as in the report.",
    "Thank the panel and the supervisor.",
]
assert len(HELP) == len(NOTES) == len(prs.slides), (len(HELP), len(NOTES), len(prs.slides))
for sl, hlp, note in zip(prs.slides, HELP, NOTES):
    if hlp:
        text(sl, 0.7, 6.98, 10.6, 0.3, [[("→  ", {"color": ACCENT, "bold": True}), (hlp, {"color": MUTED})]], size=11)
    sl.notes_slide.notes_text_frame.text = note

prs.core_properties.title = "Learning When and Where to Charge"
prs.core_properties.author = "Chaitanya Saagar"
prs.save(OUT)
os.remove(BG)
print(COUNT[0], "slides ->", OUT)
