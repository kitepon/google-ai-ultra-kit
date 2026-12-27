"""Text contrast measured from pixels, on the local CPU (method wcag-pixel-1). Pillow and numpy only, no network.

Text boxes come from a light edge-grouping detector: it finds lines of text on flat or gently shaded backgrounds and can
miss text over photographs. The result says how many boxes were measured.
"""
import numpy as np

METHOD = "wcag-pixel-1"
NEED, WINDOW_NEED, BLANK = 4.5, 3.0, 1.05
MIN_ASPECT, SAME_COLOUR = 1.2, 16
CELL, EDGE, MIN_HEIGHT, MAX_HEIGHT, GAP_CELLS = 4, 6, 8, 120, 2
CHUNK = 4_000_000  # pixels per step, so a long capture does not need gigabytes of temporary arrays
_LUT = np.array([c / 255 / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in range(256)])


def luminance(rgb):
    return _LUT[rgb] @ np.array([0.2126, 0.7152, 0.0722])


def chunks(array):
    """(first row, view of the rows) of about CHUNK pixels at a time."""
    step = max(1, CHUNK // array.shape[1])
    return ((y, array[y:y + step]) for y in range(0, len(array), step))


# shortcut: edge grouping can miss text over busy photos; swap text_boxes() for an OCR detector if used without a VLM.
def text_boxes(rgb):
    """[(x0, y0, x1, y1)] of regions that look like a line of text: dense short edges, wider than tall."""
    edge = np.zeros(rgb.shape[:2], bool)
    for y, part in chunks(edge):
        top = max(0, y - 1)  # one row above, for the vertical difference
        grey = rgb[top:y + len(part)].astype(np.int16) @ np.array([3, 6, 1], np.int16) // 10
        part[:, 1:] |= np.abs(np.diff(grey[y - top:], axis=1)) > EDGE
        edge[top + 1:y + len(part)] |= np.abs(np.diff(grey, axis=0)) > EDGE
    # long straight rules (card borders, dividers) are not text and would glue lines together
    for axis_mask in (edge, edge.T):
        run = max(3 * MAX_HEIGHT, 1)
        if axis_mask.shape[1] > run:
            for _, part in chunks(axis_mask):
                total = np.cumsum(np.pad(part, ((0, 0), (1, 0))), axis=1, dtype=np.int32)
                part[(total[:, run:] - total[:, :-run]).max(axis=1) >= run * 0.98] = False
    h, w = edge.shape
    ch, cw = (h + CELL - 1) // CELL, (w + CELL - 1) // CELL
    padded = np.zeros((ch * CELL, cw * CELL), bool)
    padded[:h, :w] = edge
    cells = padded.reshape(ch, CELL, cw, CELL).any(axis=(1, 3))
    wide = cells.copy()
    for k in range(1, GAP_CELLS + 1):
        wide[:, k:] |= cells[:, :-k]
    seen, boxes = np.zeros_like(wide), []
    for y, x in zip(*np.nonzero(wide)):
        if seen[y, x]:
            continue
        seen[y, x], stack, ys, xs = True, [(int(y), int(x))], [], []
        while stack:
            cy, cx = stack.pop()
            if cells[cy, cx]:
                ys.append(cy)
                xs.append(cx)
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < ch and 0 <= nx < cw and wide[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        x0, y0 = min(xs) * CELL, min(ys) * CELL
        x1, y1 = min(w, (max(xs) + 1) * CELL), min(h, (max(ys) + 1) * CELL)
        ys2, xs2 = np.nonzero(edge[y0:y1, x0:x1])
        if not len(ys2):
            continue
        x0, x1, y0, y1 = x0 + int(xs2.min()), x0 + int(xs2.max()) + 1, y0 + int(ys2.min()), y0 + int(ys2.max()) + 1
        if MIN_HEIGHT <= y1 - y0 <= MAX_HEIGHT:
            boxes.append((max(0, x0 - 2), max(0, y0 - 2), min(w, x1 + 2), min(h, y1 + 2)))
    return boxes


def ratio(a, b):
    return (np.maximum(a, b) + 0.05) / (np.minimum(a, b) + 0.05)


def read(px, background):
    """(contrast, text colour) of the 1% of pixels that stand out most from the background."""
    against = ratio(luminance(px), luminance(background))
    colour = np.median(px[against >= np.percentile(against, 99)], axis=0).astype(np.uint8)
    return float(ratio(luminance(colour), luminance(background))), colour


def judge(px):
    """(contrast, text, background) when the box fails, else None."""
    border = np.concatenate([px[0], px[-1], px[:, 0], px[:, -1]])
    background = np.median(border, axis=0).astype(np.uint8)
    value, colour = read(px, background)
    # a line of two colours must not be judged by its darkest words only
    height, width = px.shape[:2]
    worst = None
    for start in range(0, max(1, width - height), height):
        window = read(px[:, min(start, max(0, width - 2 * height)):][:, :2 * height], background)
        if BLANK <= window[0] < WINDOW_NEED and (worst is None or window[0] < worst[0]):
            worst = window
    if worst:
        value, colour = worst
    elif value >= NEED or value < BLANK:
        return None
    return value, colour, background


def hexa(colour):
    return "#%02X%02X%02X" % tuple(int(v) for v in colour)


def findings(failed):
    """One finding per colour pair, worst first. failed: [(contrast, text, background, box)]."""
    groups = []
    for value, colour, background, box in sorted(failed, key=lambda f: f[0]):
        for g in groups:
            if all(np.abs(np.int16(a) - np.int16(b)).max() <= SAME_COLOUR for a, b in ((g[1], colour), (g[2], background))):
                g[3].append(box)
                break
        else:
            groups.append((value, colour, background, [box]))
    out = []
    for value, colour, background, boxes in groups:
        where = "; ".join("%d,%d %dx%d" % (x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in boxes[:3])
        detail = "contrast %.2f:1, text %s on %s, needs 4.5:1 (3:1 if large text)" % (
            int(value * 100) / 100, hexa(colour), hexa(background))  # cut, not rounded: 4.498 must not read 4.50
        out.append({"category": "low_contrast", "severity": "high" if value < WINDOW_NEED else "low",
                    "where": "%s px (%d text boxes)" % (where, len(boxes)), "detail": detail})
    return out


def measure(im):
    """PIL image -> (findings, text boxes measured, boxes skipped as too narrow to be text)."""
    rgb = np.asarray(im.convert("RGB"))
    failed, measured, skipped = [], 0, 0
    for x0, y0, x1, y1 in text_boxes(rgb):
        if x1 - x0 < MIN_ASPECT * (y1 - y0):
            skipped += 1
            continue
        measured += 1
        verdict = judge(rgb[y0:y1, x0:x1])
        if verdict:
            failed.append((*verdict, (x0, y0, x1, y1)))
    return findings(failed), measured, skipped
