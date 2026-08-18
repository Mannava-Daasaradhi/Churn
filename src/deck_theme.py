"""Design system and drawing primitives for the deck.

The palette, fonts and shape helpers are lifted from the existing v2 deck so
generated slides are visually indistinguishable from the hand-made ones.
"""
from __future__ import annotations

from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

# Design system lifted from the existing deck.
NAVY = RGBColor(0x0F, 0x25, 0x40)
TEAL = RGBColor(0x14, 0xB8, 0xA6)
BODY = RGBColor(0x33, 0x3D, 0x4A)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BG = RGBColor(0xF4, 0xF7, 0xFA)
BORDER = RGBColor(0xDD, 0xE4, 0xEC)
MUTED = RGBColor(0x8A, 0x97, 0xA8)
AMBER = RGBColor(0xD9, 0x77, 0x06)
# The conclusion slide sits on a navy background and needs the inverse palette.
LIGHT = RGBColor(0xC9, 0xD4, 0xE0)
FONT = "Calibri"


def _fmt(v, d: int = 3) -> str:
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return str(v)


# --------------------------------------------------------------------------- #
# Low-level drawing helpers
# --------------------------------------------------------------------------- #
def _rect(slide, left, top, width, height, fill, line=None):
    from pptx.enum.shapes import MSO_SHAPE

    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    shape.shadow.inherit = False
    return shape


def _rounded(slide, left, top, width, height, fill, line=BORDER):
    from pptx.enum.shapes import MSO_SHAPE

    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line
        shape.line.width = Pt(1)
    shape.shadow.inherit = False
    return shape


def _textbox(slide, left, top, width, height):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    return frame


def _para(frame, text="", size=13.5, bold=False, color=BODY, space_after=6,
          first=False, align=None, italic=False):
    p = frame.paragraphs[0] if first else frame.add_paragraph()
    p.space_after = Pt(space_after)
    if align is not None:
        p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return p


def _rich(frame, parts, size=13.5, space_after=6, first=False):
    """A paragraph made of (text, bold, color) runs."""
    p = frame.paragraphs[0] if first else frame.add_paragraph()
    p.space_after = Pt(space_after)
    for text, bold, color in parts:
        run = p.add_run()
        run.text = text
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return p


def _new_slide(prs, eyebrow: str, title: str, page: str):
    """A blank slide carrying the deck's standard chrome."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    w, h = prs.slide_width, prs.slide_height
    _rect(slide, 0, 0, w, h, BG)
    _rect(slide, 0, 0, w, Inches(1.28), NAVY)
    _rect(slide, 0, Inches(1.28), w, Inches(0.05), TEAL)

    frame = _textbox(slide, Inches(0.55), Inches(0.12), Inches(12.20), Inches(1.05))
    _para(frame, eyebrow, size=11, bold=True, color=TEAL, space_after=2, first=True)
    _para(frame, title, size=30, bold=True, color=WHITE, space_after=0)

    foot = _textbox(slide, Inches(0.55), Inches(7.05), Inches(9.00), Inches(0.35))
    _para(foot, "Text Analytics  |  Customer Churn Prediction", size=10,
          color=MUTED, first=True)
    num = _textbox(slide, Inches(12.35), Inches(7.05), Inches(0.60), Inches(0.35))
    _para(num, page, size=10, color=MUTED, first=True, align=PP_ALIGN.RIGHT)
    return slide


def _table(slide, left, top, width, rows, col_widths, header_size=13,
           body_size=12, row_height=Inches(0.42)):
    """Table styled like the existing deck's model table."""
    n_rows, n_cols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, row_height * n_rows)
    table = shape.table
    for i, cw in enumerate(col_widths):
        table.columns[i].width = Inches(cw)

    for r, row in enumerate(rows):
        table.rows[r].height = row_height
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else WHITE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            for run in para.runs:
                run.font.name = FONT
                run.font.size = Pt(header_size if r == 0 else body_size)
                run.font.bold = (r == 0) or (c == 0)
                run.font.color.rgb = WHITE if r == 0 else BODY
    return table


def _clear(frame) -> None:
    """Remove every paragraph except the first, and empty that one."""
    body = frame._txBody
    for p in body.findall(
        "{http://schemas.openxmlformats.org/drawingml/2006/main}p"
    )[1:]:
        body.remove(p)
    first = frame.paragraphs[0]
    for run in list(first.runs):
        run._r.getparent().remove(run._r)


def _find(slide, name: str):
    for shape in slide.shapes:
        if shape.name == name:
            return shape
    return None


def _move_slide(prs, old_index: int, new_index: int) -> None:
    sldIdLst = prs.slides._sldIdLst
    ids = list(sldIdLst)
    sldIdLst.remove(ids[old_index])
    sldIdLst.insert(new_index, ids[old_index])


