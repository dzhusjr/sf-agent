"""Builds SF2_RL_poster_G8_v2.pptx (A1 portrait) from the KU Leuven template in SF2_RL_poster_G8.pptx.

  python build_poster.py        # then export to PDF from PowerPoint
All text, the model diagram, the tables and the health bars are native, editable PowerPoint objects; assets/ holds the pictures.
"""
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt

os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAVY, INK, YEL, RED, WHITE, BLUE, MUTE = "0E1747", "141B3C", "FFD21F", "D8232A", "FFFFFF", "257DE0", "4A5470"
prs = Presentation("SF2_RL_poster_G8.pptx")
s = prs.slides[0]
for sh in list(s.shapes):                       # keep the faculty line and the poster number of the template
    if not (sh.has_text_frame and (sh.text_frame.text.startswith("Faculty") or "Poster #5" in sh.text_frame.text)):
        sh._element.getparent().remove(sh._element)
for rel in [r for r in s.part.rels.values() if "image" in r.reltype]:
    s.part.drop_rel(rel.rId)
rgb = RGBColor.from_string


def box(x, y, w, h, fill=None, line=None, shape=MSO_SHAPE.RECTANGLE, name=None, lw=2):
    b = s.shapes.add_shape(shape, Cm(x), Cm(y), Cm(w), Cm(h))
    b.shadow.inherit = False
    if fill:
        b.fill.solid()
        b.fill.fore_color.rgb = rgb(fill)
    else:
        b.fill.background()
    if line:
        b.line.color.rgb = rgb(line)
        b.line.width = Pt(lw)
    else:
        b.line.fill.background()
    if name:
        b.name = name
    return b


def write(tf, paras, size, color=INK, align=None, bullet=False, after=6, font=None, anchor=None, margin=0.0):
    """paras: list of str or list of (text, bold[, color]) runs."""
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Cm(margin)
    tf.margin_top = tf.margin_bottom = 0
    if anchor:
        tf.vertical_anchor = anchor
    for i, p_ in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(after)
        if align:
            p.alignment = align
        if bullet:
            pr = p._p.get_or_add_pPr()
            pr.set("marL", "342000")
            pr.set("indent", "-342000")
            f = pr.makeelement(qn("a:buFont"), {"typeface": "Arial"})
            c = pr.makeelement(qn("a:buChar"), {"char": "•"})
            pr.extend([f, c])
        for r_ in ([(p_, False)] if isinstance(p_, str) else p_):
            r = p.add_run()
            r.text, r.font.bold, r.font.size = r_[0], r_[1], Pt(size)
            r.font.color.rgb = rgb(r_[2] if len(r_) > 2 else color)
            if font:
                r.font.name = font


def text(x, y, w, h, paras, size, name=None, **k):
    t = s.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    if name:
        t.name = name
    write(t.text_frame, paras, size, **k)
    return t


def heading(x, y, w, rnd, title):
    b = box(x, y, w, 1.75, NAVY, name=f"Heading {title}")
    write(b.text_frame, [[(rnd + "   ", False, YEL), (title, False, WHITE)]], 34, font="Impact",
          anchor=MSO_ANCHOR.MIDDLE, margin=0.6, after=0, align=PP_ALIGN.LEFT)


def pic(path, x, y, w, alt):
    p = s.shapes.add_picture("assets/" + path, Cm(x), Cm(y), width=Cm(w))
    p._element.nvPicPr.cNvPr.set("descr", alt)
    return p


# ------------------------------------------------------------------ title + hero
box(0, 11.88, 59.4, 5.5, NAVY, name="Title band")
text(1, 12.2, 57.4, 3, ["PLAYING STREET FIGHTER II FROM RAM"], 72, name="Title", color=YEL, font="Impact", align=PP_ALIGN.CENTER, after=0)
text(1, 15.35, 57.4, 1.6, [[("Roman Dzhus  ·  Oleksandr Zahdai", True, WHITE)]], 32, name="Authors", align=PP_ALIGN.CENTER, after=0)
pic("hero.png", 0, 17.38, 59.4, "Ryu throws a hadouken at Chun-Li on her stage (pixel art from the game)")
PX, PW = 20.9, 27.2
box(PX, 18.2, PW, 12.6, NAVY, YEL, name="Score panel", lw=4)
text(PX + 1, 18.6, PW - 2, 2.3, [[("Our agent wins more than half of its rounds", True, WHITE)], [("against each of the 12 characters", True, WHITE)]],
     27, align=PP_ALIGN.CENTER, after=0)
for i, (lab, old, new, rnd) in enumerate([("9 training opponents", .52, .79, "28%"), ("3 unseen opponents", .61, .85, "34%"), ("Sagat, the hardest one", .08, .61, "0%")]):
    y, bx, bw = 21.5 + i * 2.75, PX + 1, PW - 5.2
    text(bx, y, bw, 1.1, [[(lab, True, WHITE), (f"   (random moves: {rnd})", False, WHITE)]], 22, after=0)
    box(bx, y + 1.1, bw, 1.0, RED, WHITE, name=f"Health bar {lab}", lw=3)
    box(bx, y + 1.1, bw * new, 1.0, YEL, name="Win rate, our model")
    box(bx + bw * old - .07, y + .95, .14, 1.3, INK, name="Win rate, start model")
    text(bx + bw + .4, y + .72, 3.2, 1.7, [[(f"{new:.0%}", False, YEL)]], 44, font="Impact", after=0)
text(PX + 1, 29.75, PW - 2, .9, [[("Yellow: rounds won by our model (mean of 3 seeds). Black mark: the model it started from.", False, WHITE)]], 17, after=0)

# ------------------------------------------------------------------ columns
LX, RX, CW, IN = 1.6, 30.3, 27.5, 0.6
TOP, BOT = 32.6, 82.9
box(LX, TOP, CW, BOT - TOP, WHITE, name="Left card")
box(RX, TOP, CW, BOT - TOP, WHITE, name="Right card")
T = CW - 2 * IN

heading(LX, TOP, CW, "ROUND 1", "INTRODUCTION")
text(LX + IN, 34.7, T, 5.6, [
    [("Goal: ", True), ("beat the built-in CPU of Street Fighter II as Ryu by reading the game's memory (RAM), not its pixels.", False)],
    [("Question: ", True), ("what makes such an agent win: memory (LSTM), better inputs, or a better choice of opponents?", False)],
    [("Related work: ", True), ("pixel PPO for SF2 [4], A3C+LSTM for Little Fighter 2 [1], DQN in FightingICE [2], self-play for SF2 [3].", False)],
], 23, name="Introduction", bullet=True)

heading(LX, 41.7, CW, "ROUND 2", "DATASET / ENVIRONMENT")
text(LX + IN, 43.8, T, 5.2, [
    [("Game: ", True), ("SF2 Special Champion Edition (Genesis) in stable-retro, best of 3 rounds, medium CPU level.", False)],
    [("No fixed dataset: ", True), ("it learns by playing, on the KU Leuven cluster.", False)],
    [("Opponents: ", True), ("9 characters for training; Blanka, Dhalsim and Balrog (*) are only used for testing.", False)],
], 23, name="Environment", bullet=True)

heading(LX, 49.9, CW, "ROUND 3", "METHODS: OUR MODEL, FINAL+PRIO")
text(LX + IN, 52.0, T, 3.9, [
    [("In short: ", True), ("15 times per second the agent reads 48 numbers from memory, and a small neural network picks one of 26 moves. "
      "Nobody shows it how to fight: it is rewarded for damage dealt and rounds won, and punished for damage taken and rounds lost.", False)]],
     23, name="Model in short")

# diagram
DY = 56.3


def node(x, y, w, h, lines, fill, color=INK, line=None):
    b = box(x, y, w, h, fill, line, MSO_SHAPE.ROUNDED_RECTANGLE, name="Diagram " + lines[0])
    b.adjustments[0] = .1
    write(b.text_frame, [[(lines[0], True)]] + [[(t, False)] for t in lines[1:]], 18, color=color, align=PP_ALIGN.CENTER,
          anchor=MSO_ANCHOR.MIDDLE, after=0, margin=.15)
    return b


def arrow(a, ai, b, bi):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, 0, 0, 0, 0)
    c.begin_connect(a, ai)
    c.end_connect(b, bi)
    c.line.color.rgb = rgb(INK)
    c.line.width = Pt(3)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))


n1 = node(LX + IN, DY, 7.6, 2.75, ["Game RAM: 48 values", "health, positions, speed,", "fireballs, enemy action"], "DCE9FB")
n2 = node(LX + IN, DY + 3.15, 7.6, 1.95, ["Last 8 own moves", "one-hot, 208 values"], "DCE9FB")
n3 = node(LX + 9.5, DY + 1.25, 4.4, 2.6, ["Last 4 steps", "stacked:", "1024 inputs"], "DCE9FB")
n4 = node(LX + 15.2, DY, 4.9, 2.35, ["Policy MLP", "256 + 256, tanh"], BLUE, WHITE)
n5 = node(LX + 15.2, DY + 2.75, 4.9, 2.35, ["Value MLP", "256 + 256, tanh"], BLUE, WHITE)
n6 = node(LX + 21.4, DY, 5.5, 2.35, ["1 of 26 moves", "incl. 3 specials"], YEL)
n7 = node(LX + 21.4, DY + 2.75, 5.5, 2.35, ["State value", "(training only)"], "E6E9F0")
for a, ai, b, bi in [(n1, 3, n3, 1), (n2, 3, n3, 1), (n3, 3, n4, 1), (n3, 3, n5, 1), (n4, 3, n6, 1), (n5, 3, n7, 1)]:
    arrow(a, ai, b, bi)
text(LX + IN, DY + 5.3, T, .9, ["Fig. 1  Actor-critic network of Final+prio, 663,323 parameters, no recurrent memory."], 17, color=MUTE, after=0)

# parameter table
rows = [("Algorithm", "PPO [5], clip range 0.15", "Discount γ / GAE λ", "0.97 / 0.95"),
        ("Training", "20M steps, 3 seeds", "Entropy / value weight", "0.01 / 0.5"),
        ("Learning rate", "2.5e-4, linear to 0", "Batch / epochs", "1024 / 4"),
        ("Parallel games", "32, 256 steps each", "Decision", "every 4 frames")]
tb = s.shapes.add_table(len(rows), 4, Cm(LX + IN), Cm(62.8), Cm(T), Cm(4.8))
tb.name = "Model parameters"
tbl = tb.table
tbl.first_row = tbl.horz_banding = False
for c, w in enumerate([5.3, 8.1, 7.5, 5.4]):
    tbl.columns[c].width = Cm(w)
for r, row in enumerate(rows):
    tbl.rows[r].height = Cm(1.2)
    for c, v in enumerate(row):
        cell = tbl.cell(r, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb("EDF2FA" if r % 2 == 0 else WHITE)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        write(cell.text_frame, [[(v, c % 2 == 0)]], 19, after=0)
        cell.margin_left, cell.margin_right, cell.margin_top, cell.margin_bottom = Cm(.25), Cm(.1), 0, 0
text(LX + IN, 68.2, T, 9.4, [
    [("Warm start: ", True), ("training continues from our best earlier agent (PPO-MLP, 5M steps, 9 RAM values).", False)],
    [("New inputs: ", True), ("39 extra values show what it was blind to: fireballs, the opponent's action, walls and speed.", False)],
    [("Prioritised opponents (“prio”): ", True), ("all 9 are in play from the start. Half of the matches are drawn "
      "evenly, half by recent loss rate: Sagat gets about 18%, Chun-Li 6%.", False)],
    [("Evaluation: ", True), ("100 rounds per opponent and seed.", False)],
], 23, name="Training", bullet=True)
text(LX + IN, 78.9, T, 3.6, [
    "[1] Li et al., Deep RL for Playing 2.5D Fighting Games, arXiv:1805.02070.  [2] Halina & Guzdial, Diversity-based Deep RL for Fighting "
    "Game AI, arXiv:2211.02759.  [3] Wang et al., Two-Tier DRL and LLM Agent System for Fighting Games, arXiv:2504.07425.  "
    "[4] linyiLYi, street-fighter-ai (GitHub).  [5] Schulman et al., PPO, arXiv:1707.06347.",
    "Game graphics: Street Fighter II, © Capcom, captured from the game for educational use."], 15, name="References", color=MUTE, after=3)

# ------------------------------------------------------------------ results
heading(RX, TOP, CW, "ROUND 4", "RESULTS / DISCUSSION")
pic("fig_opponents.png", RX + .55, 34.65, 26.4, "Bar chart: rounds won against each opponent for Final+prio, Final and the start model")
text(RX + IN, 51.95, T, .9, ["Fig. 2  Rounds won per opponent (* never seen in training). Red line: random moves."], 17, color=MUTE, after=0)
pic("fig_models.png", RX + .4, 53.0, 14.2, "Bar chart: rounds won by all ten models on training and unseen opponents")
pic("fig_curves.png", RX + 14.9, 53.0, 12.2, "Line chart: training win rate over 20 million steps")
text(RX + IN, 64.15, 13.8, 1.7, ["Fig. 3  All models. Bars: 9 training opponents, red diamonds: 3 unseen. Gray: older models."], 17, color=MUTE, after=0)
text(RX + 15.1, 64.15, 11.8, 1.7, ["Fig. 4  Learning curves, mean of the 9 opponents. Bands: range over 3 seeds."], 17, color=MUTE, after=0)
text(RX + IN, 66.1, T, 7.9, [
    [("Far above chance: ", True), ("0.79 against 0.28 for random moves. The pixel CNN (0.33) is barely better than random.", False)],
    [("Choice of opponents matters: ", True), ("“prio” lifts the win rate from 0.69 to 0.79, and against Sagat from 0.13 to 0.61.", False)],
    [("It generalises: ", True), ("0.85 on 3 unseen characters (random: 0.34).", False)],
    [("More steps alone were not enough: ", True), ("0.46 after 20M with old inputs.", False)],
    [("No gain from memory yet: ", True), ("MLP and LSTM both 0.52 (1 seed).", False)],
], 23, name="Results", bullet=True)
heading(RX, 74.9, CW, "FINAL ROUND", "CONCLUSION / FUTURE WORK")
text(RX + IN, 77.0, T, 5.5, [
    [("Conclusion: ", True), ("a small network without memory wins most rounds against every character "
      "at medium level, given the right inputs and more practice against the opponents it loses to.", False)],
    [("Next: ", True), ("improve on Bison (0.55) and hard-level Guile (0.39); separate new inputs from longer training; "
      "retry the LSTM with the new inputs.", False)],
], 23, name="Conclusion", bullet=True)

prs.core_properties.title = "Playing Street Fighter II from RAM"
prs.save("SF2_RL_poster_G8_v2.pptx")
print("saved")
