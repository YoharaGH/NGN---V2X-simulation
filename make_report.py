"""
make_report.py - builds a Word report (report.docx) from the LIVE project code.

Every time you run it, it
  1. re-runs each analysis script (so figures and console tables are fresh),
  2. reads the current parameter defaults and comments straight from the source code,
  3. recomputes the headline numbers, and writes the discussion sentences from them,
  4. lists the project files with their docstrings.

So after you change a parameter or a model, just run:

    python make_report.py                 -> re-runs everything, writes report.docx
    python make_report.py --skip-run      -> reuse the last outputs (fast, text/layout tweaks only)
    python make_report.py --out my.docx   -> choose the output name

To add a new analysis, append one entry to ANALYSES below.
Requires:  pip install python-docx
"""
import argparse
import ast
import datetime
import re
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
CACHE = HERE / "report_cache"
sys.path.insert(0, str(HERE))

# ----------------------------------------------------------------------------------------
# EDIT THIS: report title and the list of analyses (one entry per script)
# ----------------------------------------------------------------------------------------
TITLE = "Communication-Aware Cooperative Emergency Braking over 5G NR-V2X"
SUBTITLE = "Impact of latency, packet loss, interference and blockage on vehicle safety"
AUTHOR = "Yohara"          # shown on the title page; change or clear as needed

ANALYSES = [
    dict(title="Baseline and ideal cooperative braking",
         script="baseline_vs_cooperative.py", figure="baseline_vs_cooperative.png",
         purpose=("Two cars drive at the same speed. Car A brakes hard at t = 0. Car B either "
                  "reacts using only its own sensor (independent driving) or also reacts to a "
                  "V2V warning that arrives instantly (cooperative driving, ideal link). This "
                  "gives the lower and upper bound on what V2V can achieve."),
         caption="Gap and speeds over time: independent (sensor-only) vs cooperative (ideal V2V)."),
    dict(title="Latency and packet-loss tolerance",
         script="latency_loss_analysis.py", figure="latency_loss_results.png",
         purpose=("The warning is now sent as a 10 Hz broadcast (the first packet is the "
                  "event-triggered warning). Each packet is delayed and may be lost; a lost "
                  "packet is recovered by the next one 100 ms later, and Car B falls back to its "
                  "own sensor if nothing useful arrives. Monte Carlo trials give the collision "
                  "rate over a grid of latency and loss."),
         caption="Collision rate and mean minimum gap versus warning latency and packet loss."),
    dict(title="Message layer validation and repeated warnings",
         script="message_layer_check.py", figure="message_layer_results.png",
         purpose=("The explicit message layer (Message objects, a delivery queue that drops or delays "
                  "packets, and Car B's controller with a link-health timeout) is checked against the "
                  "fast Monte Carlo model and a closed-form result. It also tests sending the event "
                  "warning several times a few milliseconds apart."),
         caption="Effect of repeating the event warning (left) and agreement of three models (right)."),
    dict(title="5.9 GHz channel model",
         script="channel_model_analysis.py", figure="channel_model_results.png",
         purpose=("The fixed loss probability is replaced by a physical model: path loss, "
                  "shadowing, fast fading, optional blockage and an SINR threshold decide "
                  "whether each packet is decoded. This shows how much link margin exists at the "
                  "scenario distance and how blockage and interference consume it."),
         caption="Packet delivery ratio versus distance, and safety versus interference level."),
    dict(title="Traffic density and interference",
         script="traffic_density_analysis.py", figure="traffic_density_results.png",
         purpose=("Other vehicles share the radio resources, so some of them transmit on the same "
                  "resource as Car A's packet and interfere at Car B. The number of interferers is "
                  "random and grows with traffic density. This links vehicle density to packet "
                  "delivery and then to collision rate."),
         caption="PDR versus distance and density, and safety versus traffic density."),
    dict(title="Technology comparison: 802.11p, NR-V2X, VLC and a hybrid",
         script="technology_comparison.py", figure="technology_comparison.png",
         purpose=("Four abstracted links are compared at the scenario gap: IEEE 802.11p (DSRC), NR-V2X "
                  "sidelink, VLC, and an NR-V2X + VLC hybrid, with and without a truck blocking the "
                  "path. These are simple parameter-driven models, so the comparison is illustrative: "
                  "it shows mechanisms (channel congestion, line-of-sight dependence), not a verdict "
                  "on which technology is better."),
         caption="PDR versus distance, delivery delay versus density, and collision rate in two situations."),
    dict(title="Robustness across initial gap and speed",
         script="scenario_sweep.py", figure="scenario_sweep.png",
         purpose=("Collision rate is swept over the initial gap at 60, 90 and 100 km/h for independent "
                  "braking (including a fairer, earlier sensor trigger), an ideal V2V link, and NR-V2X "
                  "with and without blockage. The console output also reports reaction delay and "
                  "minimum time-to-collision."),
         caption="Collision rate versus initial gap for three speeds."),
    dict(title="Safety envelope (key result)",
         script="safety_envelope.py", figure="safety_envelope.png",
         purpose=("Communication metrics are converted into a safety requirement: for a given "
                  "latency, what is the minimum packet delivery ratio the link must provide to keep "
                  "the collision rate below a target? The real NR-V2X link is then placed on top "
                  "of this envelope to see which conditions are safe."),
         caption="Minimum PDR needed versus latency (left) and collision rate by scenario (right)."),
]

REPRODUCE = [
    "pip install -r requirements.txt",
    "python run_all.py            # regenerate every figure and table",
    "python make_report.py        # rebuild this report",
    "python demo_animation.py     # interactive demo",
]

# ----------------------------------------------------------------------------------------
# Pastel palette (light backgrounds only)
# ----------------------------------------------------------------------------------------
HEAD = RGBColor(0x4A, 0x6B, 0x8A)
TEXT = RGBColor(0x33, 0x33, 0x33)
FILL_HEAD, FILL_ALT, FILL_CODE, FILL_NOTE = "DCEBFA", "F7FAFD", "F6F3EC", "E4F3EA"


# ----------------------------------------------------------------------------------------
# Small python-docx helpers
# ----------------------------------------------------------------------------------------
def shade_cell(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def shade_par(par, fill):
    pPr = par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def style_doc(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    normal.font.color.rgb = TEXT
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    normal.paragraph_format.space_after = Pt(6)
    for name, size in (("Heading 1", 17), ("Heading 2", 13.5), ("Heading 3", 11.5)):
        st = doc.styles[name]
        st.font.name, st.font.size, st.font.bold = "Calibri", Pt(size), True
        st.font.color.rgb = HEAD
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(14), Pt(6)
        st.paragraph_format.keep_with_next = True


def add_footer(doc, text):
    par = doc.sections[0].footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run(text + "   |   page ")
    run.font.size = Pt(8); run.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
    r = par.add_run(); r.font.size = Pt(8); r.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
    for kind, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = txt
        r._r.append(el)


def para(doc, text="", bold=False, italic=False, size=None, align=None, color=None, after=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold, run.italic = bold, italic
    if size: run.font.size = Pt(size)
    if color: run.font.color.rgb = color
    if align: p.alignment = align
    if after is not None: p.paragraph_format.space_after = Pt(after)
    return p


def rich(doc, parts, style=None):
    """parts = list of (text, bold) tuples; returns the paragraph."""
    p = doc.add_paragraph(style=style)
    for text, bold in parts:
        p.add_run(text).bold = bold
    return p


def bullet(doc, text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        p.add_run(bold_prefix).bold = True
    p.add_run(text)
    p.paragraph_format.space_after = Pt(3)
    return p


def note(doc, text):
    p = doc.add_paragraph()
    p.add_run(text).font.size = Pt(10)
    shade_par(p, FILL_NOTE)
    p.paragraph_format.left_indent = p.paragraph_format.right_indent = Cm(0.2)
    return p


def code_block(doc, text, size=7.5):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Cm(0.15)
    shade_par(p, FILL_CODE)
    lines = text.rstrip().splitlines() or [""]
    for i, line in enumerate(lines):
        run = p.add_run(line)
        run.font.name, run.font.size = "Consolas", Pt(size)
        run._r.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        if i < len(lines) - 1:
            run.add_break()
    return p


def table(doc, header, rows, widths=None, size=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(size)
        shade_cell(c, FILL_HEAD)
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
            if k % 2: shade_cell(cells[i], FILL_ALT)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1)
    if widths:
        for row in t.rows:
            for c, w in zip(row.cells, widths):
                c.width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, path, caption, width=16.5):
    if Path(path).exists():
        doc.add_picture(str(path), width=Cm(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        para(doc, caption, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER,
             color=RGBColor(0x66, 0x66, 0x66))
    else:
        note(doc, f"[Figure missing: {Path(path).name} - run the analysis script first.]")


# ----------------------------------------------------------------------------------------
# Reading the live code
# ----------------------------------------------------------------------------------------
def dataclass_table(cls):
    """Rows (name, default, unit/description) read from the dataclass and its inline comments."""
    src = (HERE / {"Params": "vehicle.py", "ChannelParams": "channel.py",
                   "TrafficParams": "comms.py", "DSRCParams": "technologies.py",
                   "VLCParams": "technologies.py"}[cls.__name__]).read_text().splitlines()
    comments, inside = {}, False
    for line in src:
        if re.match(rf"\s*class {cls.__name__}\b", line):
            inside = True; continue
        if inside and re.match(r"\S", line) and not line.startswith("#"):
            break
        m = re.match(r"\s+(\w+)\s*:\s*[^=#]+=\s*[^#]+?(?:#\s*(.*))?$", line)
        if inside and m and m.group(2):
            comments[m.group(1)] = m.group(2).strip()
    obj = cls()
    return [(f.name, f"{getattr(obj, f.name)}", comments.get(f.name, "")) for f in fields(cls)]


def project_files():
    rows = []
    for f in sorted(HERE.glob("*.py")):
        if f.name == Path(__file__).name:
            continue
        try:
            doc = ast.get_docstring(ast.parse(f.read_text())) or ""
        except SyntaxError:
            doc = "(syntax error)"
        first = doc.strip().splitlines()[0] if doc.strip() else ""
        first = re.sub(r"^\S+\.py\s*-\s*", "", first)
        rows.append((f.name, first))
    return rows


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def run_analysis(entry, skip):
    """Run one script (or load its cached output) and return (ok, console_text)."""
    CACHE.mkdir(exist_ok=True)
    cache_file = CACHE / (entry["script"] + ".txt")
    if skip and cache_file.exists():
        return True, cache_file.read_text()
    print(f"  running {entry['script']} ...", flush=True)
    res = subprocess.run([sys.executable, entry["script"]], cwd=HERE, capture_output=True, text=True)
    text = res.stdout + (("\n[stderr]\n" + res.stderr) if res.returncode else "")
    cache_file.write_text(text)
    return res.returncode == 0, text


# ----------------------------------------------------------------------------------------
# Live headline numbers (recomputed from the current code each time)
# ----------------------------------------------------------------------------------------
def headline_numbers():
    from dataclasses import replace
    import channel as ch
    from comms import NRV2XDenseLink, TrafficParams, PERIOD
    from safety import SafetyModel, gap_cruising
    from vehicle import Params, run_scenario

    p = Params()
    rng = np.random.default_rng(7)
    sm = SafetyModel(p)
    gap_fn = lambda t: gap_cruising(t, p)
    ind = run_scenario(p, cooperative=False)[0]
    ideal = run_scenario(p, cooperative=True, v2v_arrival_time=0.0)[0]
    base = ch.ChannelParams()
    snr0 = float(ch.sinr_db(p.gap0, base, 0.0, 1.0))
    t_crit = float(sm.max_tolerable_arrival())

    def min_pdr(lat, target):
        if lat > t_crit:
            return float("nan")
        m = int(np.floor((t_crit - lat) / PERIOD)) + 1
        return 1.0 - target ** (1.0 / m)

    scen = [("Light traffic (50 veh/km), clear line of sight", 50, 0),
            ("Dense traffic (300 veh/km), clear line of sight", 300, 0),
            ("Dense traffic (300 veh/km), 10 dB blockage", 300, 10),
            ("Dense traffic (300 veh/km), 20 dB blockage", 300, 20)]
    rows, mid_lat = [], 0.011
    for name, rho, b in scen:
        L = NRV2XDenseLink(replace(base, blockage_db=b), TrafficParams(density_per_km=rho))
        pdr = L.pdr(p.gap0, 20000, rng)
        coll = sm.evaluate(L.first_arrival(4000, rng, gap_fn))["collision_rate"]
        rows.append(dict(name=name, pdr=pdr, coll=coll, need=min_pdr(mid_lat, 0.01)))
    return dict(p=p, ind=ind, ideal=ideal, snr0=snr0, margin=snr0 - base.sinr_threshold_db,
                thr=base.sinr_threshold_db, t_crit=t_crit, t_sensor=float(sm.t_sensor_brake),
                scen=rows, min_pdr=min_pdr)


# ----------------------------------------------------------------------------------------
# Report assembly
# ----------------------------------------------------------------------------------------
def build(out_path, skip_run):
    from channel import ChannelParams
    from comms import TrafficParams
    from technologies import DSRCParams, VLCParams
    from vehicle import Params

    print("Computing headline numbers ...", flush=True)
    H = headline_numbers()
    p = H["p"]

    print("Running analyses ..." if not skip_run else "Using cached analysis output ...", flush=True)
    outputs = [run_analysis(a, skip_run) for a in ANALYSES]

    doc = Document()
    style_doc(doc)
    add_footer(doc, TITLE)

    # ---- title block ----
    para(doc, TITLE, bold=True, size=22, color=HEAD, after=4)
    para(doc, SUBTITLE, size=13, color=RGBColor(0x66, 0x66, 0x66), after=8)
    stamp = datetime.datetime.now().strftime("%d %B %Y, %H:%M")
    sha = git_commit()
    meta = (f"{AUTHOR}  |  generated automatically on {stamp}" if AUTHOR else f"Generated on {stamp}")
    para(doc, meta + (f"  |  code version {sha}" if sha else ""), size=9,
         color=RGBColor(0x88, 0x88, 0x88), after=14)

    # ---- 1. introduction ----
    doc.add_heading("1. Objective", level=1)
    para(doc, "Autonomous vehicles rely mainly on their own sensors (camera, radar, lidar), but a "
              "sensor only reacts once danger is already visible. Vehicle-to-vehicle (V2V) "
              "communication lets a braking car warn the cars behind it earlier. This project "
              "measures how much safety that early warning adds when it travels over a realistic "
              "5G NR-V2X sidelink, and how much latency, packet loss, interference and blockage the "
              "benefit can tolerate.")
    rich(doc, [("Research question: ", True),
               ("for a given warning latency, what minimum packet delivery ratio must the V2V link "
                "provide so that cooperative braking keeps the collision rate below a target, and do "
                "realistic traffic and blockage conditions meet that requirement?", False)])
    para(doc, "Scenario", bold=True, after=2)
    bullet(doc, f"Both cars drive at {p.v0:.0f} m/s ({p.v0 * 3.6:.0f} km/h) with a {p.gap0:.0f} m gap.")
    bullet(doc, f"Car A brakes at {p.a_decel_A:.0f} m/s² from t = 0; Car B can brake at {p.a_decel_B:.0f} m/s².")
    bullet(doc, "Independent driving: Car B brakes only when its own sensor sees a short "
                f"time-to-collision (below {p.ttc_threshold} s, after a {p.sensor_delay} s perception delay).")
    bullet(doc, "Cooperative driving: Car B also brakes on a received V2V warning, and falls back to its "
                "own sensor if the warning is late or lost.")

    # ---- 2. headline results ----
    doc.add_heading("2. Key results at a glance", level=1)
    ind, ideal = H["ind"], H["ideal"]
    table(doc, ["Measure", "Value"], [
        ("Independent driving (sensor only)",
         f"{'collision' if ind['collision'] else 'no collision'}, minimum gap {ind['min_gap_m']:.1f} m, "
         f"braking starts at {H['t_sensor']:.2f} s"),
        ("Cooperative driving, ideal link",
         f"{'collision' if ideal['collision'] else 'no collision'}, minimum gap {ideal['min_gap_m']:.1f} m"),
        ("Latest warning arrival that still avoids a collision", f"{H['t_crit'] * 1000:.0f} ms after Car A starts braking"),
        (f"Link margin at the {p.gap0:.0f} m scenario gap",
         f"{H['margin']:.0f} dB (mean SINR {H['snr0']:.1f} dB vs {H['thr']:.0f} dB threshold)"),
        ("Minimum PDR for <= 1% collisions at 10 ms latency", f"{H['min_pdr'](0.01, 0.01) * 100:.0f}%"),
        ("Minimum PDR for <= 1% collisions at 400 ms latency", f"{H['min_pdr'](0.40, 0.01) * 100:.0f}%"),
    ], widths=[7.5, 9.0])
    para(doc, "Real NR-V2X link versus the safety requirement", bold=True, after=2)
    table(doc, ["Scenario", "Packet delivery ratio", "PDR needed (<= 1%)", "Collision rate", "Verdict"],
          [(r["name"], f"{r['pdr'] * 100:.1f}%", f"{r['need'] * 100:.0f}%", f"{r['coll'] * 100:.1f}%",
            "meets requirement" if r["pdr"] >= r["need"] else "below requirement") for r in H["scen"]],
          widths=[6.3, 2.6, 2.6, 2.3, 2.7], size=8.5)

    # ---- 3. method ----
    doc.add_heading("3. System model and assumptions", level=1)
    doc.add_heading("3.1 Vehicle and braking model", level=2)
    para(doc, "Both cars are point-mass kinematic models stepped in 1 ms increments. Car B decides to "
              "brake on whichever comes first: its own sensor condition (time-to-collision below a "
              "threshold, after a perception delay) or the arrival of a V2V warning (after a short "
              "processing delay). Either decision is followed by an actuation delay before the brakes act.")
    para(doc, "time-to-collision = gap / (v_B - v_A)", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_heading("3.2 Messaging", level=2)
    para(doc, "Car A broadcasts a status message every 100 ms (10 Hz), as in standard V2X safety "
              "messaging. The first message at t = 0 is the event-triggered emergency-braking "
              "warning; the later periodic messages still carry the braking flag, so a lost packet is "
              "recovered by the next one at a cost of 100 ms.")
    para(doc, "The messaging is implemented twice on purpose. An explicit message layer (Message objects, a "
              "delivery queue that drops or delays each packet, and a controller on Car B with a "
              "link-health timeout and sensor fallback) is easy to explain and is used to validate the "
              "fast vectorised Monte Carlo model used for the large sweeps.")
    doc.add_heading("3.3 Radio channel", level=2)
    para(doc, "Reception is decided per packet from the received power, the interference and noise:")
    para(doc, "PL(d) = 32.4 + 20 log10(d) + 20 log10(f_c)      [dB, d in m, f_c in GHz]",
         italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    para(doc, "P_rx = P_tx + G_tx + G_rx - PL(d) - blockage + shadowing + 10 log10(fading)",
         italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
    para(doc, "SINR = P_rx / (noise + interference);   packet received if SINR >= threshold",
         italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Interference comes from other vehicles that happen to pick the same radio resource as "
              "Car A's packet. Each of the other vehicles within range does so with probability "
              "1 / (resource pool size), so the number of interferers is Poisson distributed and grows "
              "with traffic density. This is a deliberate simplification of sidelink Mode 2: it has "
              "no channel sensing or resource reselection, so it is more pessimistic about collisions.")
    doc.add_heading("3.4 Safety evaluation", level=2)
    para(doc, "Car B's outcome depends only on when it starts braking, so the minimum gap is tabulated "
              "once as a function of braking start time (closed-form kinematics) and looked up for "
              "thousands of random trials. This fast evaluator is cross-checked against the "
              "time-stepped simulator. For independent losses with 10 Hz repeats, the collision "
              "probability has a closed form:")
    para(doc, "P(collision) = loss^m,    m = floor((t_crit - latency) / 0.1 s) + 1,    "
              "PDR_min = 1 - target^(1/m)", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_heading("3.5 Technology comparison models", level=2)
    para(doc, "IEEE 802.11p, VLC and a hybrid link are modelled as simple parameter sets rather than full "
              "simulators. 802.11p uses the same radio channel with a higher decoding threshold, plus a "
              "MAC whose loss and delay grow with the channel busy ratio set by traffic density. VLC needs "
              "line of sight, has a short range and very low latency. The hybrid uses NR-V2X and VLC in "
              "parallel, and Car B uses whichever warning arrives first. All of these numbers are "
              "assumptions, so the comparison is illustrative.")
    doc.add_heading("3.6 Parameters (read live from the code)", level=2)
    for cls, caption in ((Params, "Vehicle and scenario parameters (vehicle.py)"),
                         (ChannelParams, "Channel parameters (channel.py)"),
                         (TrafficParams, "Traffic and interference parameters (comms.py)"),
                         (DSRCParams, "802.11p (DSRC) comparison model (technologies.py)"),
                         (VLCParams, "VLC comparison model (technologies.py)")):
        para(doc, caption, bold=True, after=2)
        table(doc, ["Parameter", "Value", "Meaning"], dataclass_table(cls), widths=[4.2, 2.6, 9.7], size=8.5)
    note(doc, "Every value above is an assumption chosen to be reasonable, not a measurement. "
              "Check the channel model against 3GPP TR 37.885 before quoting exact figures.")

    # ---- 4. implementation ----
    doc.add_heading("4. Implementation", level=1)
    para(doc, "The simulation is written in Python (NumPy for the Monte Carlo and channel model, "
              "Matplotlib for the figures). The code is split into small modules, each with one job:")
    table(doc, ["File", "Purpose"], project_files(), widths=[5.0, 11.5], size=8.5)

    # ---- 5. results per analysis ----
    doc.add_heading("5. Results", level=1)
    for i, (entry, (ok, text)) in enumerate(zip(ANALYSES, outputs), start=1):
        doc.add_heading(f"5.{i} {entry['title']}", level=2)
        para(doc, entry["purpose"])
        figure(doc, HERE / entry["figure"], f"Figure 5.{i}: {entry['caption']}")
        para(doc, "Console output", bold=True, after=2)
        code_block(doc, text if ok else "[This script failed - details below]\n" + text)

    # ---- 6. discussion (sentences built from live numbers) ----
    doc.add_heading("6. Discussion", level=1)
    good = [r for r in H["scen"] if r["pdr"] >= r["need"]]
    bad = [r for r in H["scen"] if r["pdr"] < r["need"]]
    bullet(doc, f"{'Without V2V the follower collides' if ind['collision'] else 'Without V2V the follower avoids the collision'} "
                f"(its sensor starts braking at {H['t_sensor']:.2f} s), whereas an ideal V2V warning keeps "
                f"a minimum gap of {ideal['min_gap_m']:.1f} m.", "Benefit of V2V. ")
    bullet(doc, f"A warning that arrives within {H['t_crit'] * 1000:.0f} ms of the start of braking still "
                f"prevents the collision; the 10 Hz repeats make the system tolerant to random packet loss.",
           "Latency and loss. ")
    bullet(doc, f"At the {p.gap0:.0f} m gap the link has about {H['margin']:.0f} dB of margin, so distance "
                "alone does not break it. Failures come from interference and blockage consuming that margin.",
           "Link margin. ")
    if good:
        bullet(doc, "Meets the 1% safety requirement: " + "; ".join(r["name"] for r in good) + ".",
               "Safe conditions. ")
    if bad:
        bullet(doc, "Below the requirement: " + "; ".join(
            f"{r['name']} (PDR {r['pdr'] * 100:.0f}%, {r['coll'] * 100:.0f}% collisions)" for r in bad) + ".",
               "Unsafe conditions. ")
    bullet(doc, "The safety requirement rises steeply as latency approaches the critical time, so a link "
                "that is adequate at low latency may be inadequate under congestion delay.",
           "Design implication. ")

    doc.add_heading("7. Novelty and contribution", level=1)
    para(doc, "Most V2X studies stop at communication metrics (throughput, PDR, delay). This work "
              "translates those metrics directly into a safety outcome (collision rate and minimum gap) "
              "and derives the minimum link reliability needed for a given latency, then tests whether "
              "realistic 5G NR-V2X traffic and blockage conditions meet that requirement.")

    doc.add_heading("8. Limitations", level=1)
    for t in ("Simulation only: no hardware, and no real vehicle dynamics beyond a point-mass model.",
              "The size of the V2V benefit depends on the sensor-only baseline. With the default 1.5 s "
              "time-to-collision trigger the sensor-only car cannot stop even for a stationary obstacle, "
              "so a sweep with an earlier trigger is included; always quote the benefit against a "
              "baseline you can defend.",
              "The 802.11p, VLC and hybrid models are abstracted and assumption-driven (for example, the "
              "802.11p model has no interference term, and NR-V2X sensing efficiency is assumed), so the "
              "technology comparison shows mechanisms, not a ranking of the technologies.",
              "Simplified channel: LOS path-loss form without a breakpoint distance, one fixed blockage "
              "value per scenario, and shadowing correlated only within one braking event.",
              "Simplified resource allocation: random resource choice with no sensing or reselection, which "
              "overestimates collisions compared with real sidelink Mode 2.",
              "Latency is drawn from a fixed 2-20 ms range and does not grow with congestion.",
              "Single scenario (two cars, straight road, one braking profile): results show trends, not "
              "a safety certification."):
        bullet(doc, t)

    doc.add_heading("9. How to reproduce", level=1)
    code_block(doc, "\n".join(REPRODUCE), size=9)

    doc.save(out_path)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the project report from live results.")
    ap.add_argument("--out", default="report.docx")
    ap.add_argument("--skip-run", action="store_true", help="reuse cached analysis output")
    a = ap.parse_args()
    build(HERE / a.out if not Path(a.out).is_absolute() else Path(a.out), a.skip_run)