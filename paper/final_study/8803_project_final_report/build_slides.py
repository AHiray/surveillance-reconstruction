"""Build editable PowerPoint and a matching vector PDF from the same slide layout."""

from pathlib import Path
from io import BytesIO
import fitz
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE
from pptx.enum.dml import MSO_THEME_COLOR

D = Path(__file__).resolve().parent
ppt = Presentation()
ppt.slide_width, ppt.slide_height = Pt(960), Pt(540)
doc = fitz.open()
INK = "19363E"
BLUE = "136978"
GRAY = "496069"
PALE = "E7F0EF"
ORANGE = "A6542E"
WHITE = "FFFFFF"
notes = []


def c(col):
    return tuple(bytes.fromhex(col)[k] / 255 for k in range(3))


def text(x, y, t, size=22, w=860, bold=False, col=INK):
    for k, line in enumerate(t.split("\n")):
        yy = y + k * size * 1.34
        shape = slide.shapes.add_textbox(Pt(x), Pt(yy), Pt(w), Pt(size * 1.45))
        tf = shape.text_frame
        tf.word_wrap = False
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_top = tf.margin_left = tf.margin_right = tf.margin_bottom = 0
        r = tf.paragraphs[0].add_run()
        r.text = line
        r.font.name = "Arial"
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = RGBColor.from_string(col)
        font = "hebo" if bold else "helv"
        width = fitz.get_text_length(line, fontname=font, fontsize=size)
        assert x + width < 954, (line, width)
        page.insert_text(
            (x, yy + size), line, fontsize=size, fontname=font, color=c(col)
        )


def rect(x, y, w, h, col):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Pt(x), Pt(y), Pt(w), Pt(h))
    s.fill.solid()
    s.fill.fore_color.rgb = RGBColor.from_string(col)
    s.line.fill.background()
    page.draw_rect(fitz.Rect(x, y, x + w, y + h), color=None, fill=c(col))


def image(file, x, y, w):
    with fitz.open(D / "figures" / file) as f:
        box = f[0].rect
        h = w * box.height / box.width
        pix = f[0].get_pixmap(matrix=fitz.Matrix(2, 2))
        slide.shapes.add_picture(
            BytesIO(pix.tobytes("png")), Pt(x), Pt(y), Pt(w), Pt(h)
        )
        page.show_pdf_page(fitz.Rect(x, y, x + w, y + h), f, 0)


def start(time, title, script):
    global slide, page
    slide = ppt.slides.add_slide(ppt.slide_layouts[6])
    page = doc.new_page(width=960, height=540)
    slide.notes_slide.notes_text_frame.text = time + "  " + script
    notes.append(time + "  " + title + "\n" + script)
    text(45, 29, "8803 EPI     /     GEORGIA TECH", 12, bold=True, col=BLUE)
    text(45, 64, title, 31, bold=True)
    rect(45, 490, 870, 1, PALE)
    text(45, 502, "Lucheng Fu  /  Arnav Hiray", 12, col=GRAY)
    text(876, 502, str(len(notes)) + " / 10", 12, col=GRAY, w=70)


def takeaway(t):
    rect(45, 417, 870, 58, PALE)
    text(61, 432, t, 19, bold=True, col=BLUE)


def rows(labels, vals, x=55, y=175, step=53):
    for i, (label, val) in enumerate(zip(labels, vals)):
        text(x, y + step * i, label, 21)
        text(550, y + step * i, val, 21, bold=True, col=BLUE)


start(
    "0:00-0:45",
    "From Forecasting to Reconstruction",
    "Open with one missing week. A blank in a reporting system is not a zero. Ask the audience to imagine drawing the part of a curve nobody saw. State the full project title and distinguish historical reconstruction from forecasting.",
)
text(
    46,
    131,
    "Evaluating Time Series Foundation Models\nfor Epidemic Surveillance",
    29,
    col=BLUE,
)
text(
    46,
    262,
    "How much of a missing epidemic curve can we recover\nfrom the reports on either side?",
    25,
)
text(46, 393, "Lucheng Fu   and   Arnav Hiray", 20, bold=True)
start(
    "0:45-1:50",
    "A missed sample leaves two different questions",
    "The proposal used forecast errors to weight four ways of filling wastewater histories. The milestone found little gain over equal weighting. If a sample was never collected, forecast error cannot tell us whether the historical concentration was right. We switched to masking real Tycho reports so that the hidden values could be checked, then returned to the original application with the method fixed.",
)
text(48, 144, "Our proposal", 17, bold=True, col=BLUE)
text(
    48, 178, "Would filling a sparse wastewater history improve the next forecast?", 23
)
text(48, 263, "Our final experiment", 17, bold=True, col=BLUE)
text(48, 297, "Hide known measles reports. Can a model reconstruct those weeks?", 23)
takeaway("A historical estimate and a future forecast require separate tests.")
start(
    "1:50-2:50",
    "What the model sees",
    "Point to the dark dots before discussing the dashed hidden observations. This is one Connecticut validation window, not a chosen success case. The primary test uses 26-week tiles. Keep exact reported zeros, leave naturally missing slots blank, and hide only reports that can later serve as targets. A later observed week is allowed inside a retrospective window.",
)
image("example.pdf", 44, 145, 585)
text(646, 157, "Project Tycho", 21, bold=True, col=BLUE)
text(
    646,
    202,
    "US weekly measles reports\n\n148 original test windows\n\n15,928 masked targets",
    17,
)
takeaway("Every method sees the same reports and is scored on the same hidden weeks.")
start(
    "2:50-4:10",
    "Two forecasts give the gap two boundaries",
    "Read the top arrow from left to right. Continue past the hidden interval until the model predicts the observed reports on the right. Read the lower arrow the other way. A forecast near its own starting point has more weight in the blend. At a leading or trailing edge only one direction is supported. Both calls reuse exactly the same frozen weights.",
)
image("directions.pdf", 78, 133, 805)
takeaway("Run the same frozen Chronos model in both directions.")
start(
    "4:10-5:10",
    "Use errors we can actually observe",
    "Suppose the forward forecast stays low when the next observed weeks are high. Correcting the missing weeks makes sense only to the extent that errors at those horizons tend to move together. Nearby reports often repeat the same evidence. Use a correlation learned on training states, solve for the joint correction, and finally combine the two directions. No fine-tuning of Chronos.",
)
rows(
    [
        "Forecast to known weeks",
        "Check how the errors move together",
        "Correct the hidden weeks",
    ],
    [
        "Observed minus predicted",
        "Correlation from 1940-49",
        "Blend the corrected directions",
    ],
    y=153,
    step=72,
)
takeaway("Only the residual correlation is learned from historical training reports.")
start(
    "5:10-6:20",
    "The best method depends on which gaps we score",
    "These are two prespecified external cohorts, later reused for the full seven-way baseline comparison. Error is MAE in weekly cases, computed per jurisdiction and averaged. Point out the reversal between columns and the two long-gap rows. The report includes the mean, linear interpolation, PCHIP, GP and MOMENT, plus RMSE for all seven.",
)
text(50, 141, "Panel", 16, bold=True, col=GRAY)
text(490, 141, "Joint Chronos", 16, bold=True, col=BLUE)
text(706, 141, "Kalman", 16, bold=True, col=GRAY)
for i, (a, b, k) in enumerate(
    [
        ("1966-67   All gaps", "13.76", "14.28"),
        ("1968-69   All gaps", "5.58", "5.50"),
        ("1966-67   Long internal", "13.70", "13.35"),
        ("1968-69   Long internal", "6.02", "5.59"),
    ]
):
    yy = 180 + 52 * i
    text(50, yy, a, 21)
    text(490, yy, b, 22, bold=True, col=BLUE)
    text(706, yy, k, 22)
takeaway(
    "Joint Chronos led overall in the first period. Kalman led on long gaps in both."
)
start(
    "6:20-7:20",
    "Most of the gain came from the second direction",
    "Hold the backbone fixed. Trace the first row from left to right. Forward to bidirectional is the largest change. Endpoint correction helps in one period and hurts in the other. For joint minus bidirectional, the paired 95% intervals on long-gap MAE include zero in both periods. A good framework does not establish that every component is necessary.",
)
text(50, 150, "Long-gap MAE", 16, bold=True, col=GRAY)
for x, s in [
    (50, "Period"),
    (242, "Forward"),
    (409, "Two sides"),
    (585, "Endpoint"),
    (754, "Joint"),
]:
    text(x, 210, s, 18, bold=True, col=BLUE)
for y, items in [
    (260, ["1966-67", "17.01", "13.93", "13.83", "13.70"]),
    (315, ["1968-69", "7.05", "6.02", "6.20", "6.02"]),
]:
    for x, s in zip([50, 242, 409, 585, 754], items):
        text(x, y, s, 23)
takeaway(
    "Joint correction saved another 0.23 cases in one period and under 0.01 in the other."
)
start(
    "7:20-8:15",
    "A better average can explain a better curve",
    "The bars partition squared error. Positive values favor Chronos. In 1972-73, when Chronos improved on Kalman, 82 percent of the gain was in the mean and just 3 percent was in curvature. In the preceding period the squared-error comparison went the other way. Avoid extending the 82 percent figure to all data or calling reporting noise an epidemic peak.",
)
image("shape.pdf", 100, 132, 765)
takeaway("In 1972-73, the gap average accounted for 82% of the squared-error gain.")
start(
    "8:15-9:15",
    "Back to wastewater: should we fill first?",
    "Twelve new CDC sites were chosen using pre-2024 metadata. Every route uses the same 56-day history, 14-day forecasting model, 381 origins and 1,746 exact future targets. The median window has just 16 measured days. Native missing values beat our reconstruction at ten sites. These scores answer a forecasting question in log concentration units.",
)
rows(
    ["Linear interpolation", "Joint reconstruction", "Raw history with missing values"],
    ["0.398", "0.377", "0.353"],
    y=163,
    step=66,
)
text(
    50,
    365,
    "14-day forecast MAE in log concentration units; 12 previously unused sites.",
    16,
    col=GRAY,
)
takeaway("Raw histories gave the most accurate forecasts at 10 of the 12 sites.")
start(
    "9:15-10:00",
    "What the evidence supports",
    "Close with three decisions. Use both sides for retrospective reconstruction. Keep a statistical smoother in the benchmark and distinguish level from peak shape. For downstream forecasting, test the raw history first. Invite questions at ten minutes, leaving two minutes for questions and transition. If asked about deployment, explain that no historical release vintages were available.",
)
text(50, 145, "Historical reconstruction", 18, bold=True, col=BLUE)
text(50, 181, "Use both sides. Keep Kalman as a serious comparator.", 24)
text(50, 267, "Surveillance interpretation", 18, bold=True, col=BLUE)
text(50, 303, "An estimated average is easier to defend than an unseen peak date.", 23)
takeaway("For future forecasts, always check the original sparse input.")
ppt.save(D / "presentation.pptx")
doc.save(D / "presentation.pdf", deflate=True, garbage=4)
(D / "speaker_notes.txt").write_text(
    "10-minute rehearsal plan. Reserve 10:00-12:00 for questions and transition.\n\n"
    + "\n\n".join(notes)
    + "\n"
)
