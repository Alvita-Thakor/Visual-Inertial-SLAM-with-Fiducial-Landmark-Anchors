"""Printable DICT_4X4_50 marker pages and a calibration checkerboard (A4, exact scale)."""
import cv2
import numpy as np

A4_CM = (21.0, 29.7)


def _px(cm, dpi):
    return int(round(cm / 2.54 * dpi))


def marker_sheet(ids, dpi=150, size_cm=6.0, margin_cm=1.2, gap_cm=1.6):
    """Lays markers out on as many A4 pages as needed.  `size_cm` is the edge of the
    black square (the value to enter as 'marker size' in the app)."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    W, H = _px(A4_CM[0], dpi), _px(A4_CM[1], dpi)
    s, m, g = _px(size_cm, dpi), _px(margin_cm, dpi), _px(gap_cm, dpi)
    cols = max(1, (W - 2 * m + g) // (s + g))
    rows = max(1, (H - 2 * m - _px(1.0, dpi) + g) // (s + g))
    per = cols * rows
    pages = []
    for p0 in range(0, len(ids), per):
        page = np.full((H, W), 255, np.uint8)
        for k, mid in enumerate(ids[p0:p0 + per]):
            r, c = divmod(k, cols)
            x = m + c * (s + g) + (W - 2 * m - cols * s - (cols - 1) * g) // 2
            y = m + _px(1.0, dpi) + r * (s + g)
            page[y:y + s, x:x + s] = cv2.aruco.generateImageMarker(d, int(mid), s)
            cv2.putText(page, f"ID {mid}", (x, y + s + _px(0.55, dpi)), cv2.FONT_HERSHEY_SIMPLEX,
                        dpi / 150 * 0.7, 0, max(1, dpi // 150), cv2.LINE_AA)
        cv2.putText(page, f"ArUco DICT_4X4_50 - black square = {size_cm:.1f} cm - print at 100% (no 'fit to page')",
                    (m, m), cv2.FONT_HERSHEY_SIMPLEX, dpi / 150 * 0.45, 0, 1, cv2.LINE_AA)
        pages.append(page)
    return pages


def checkerboard_page(cols=9, rows=6, square_cm=2.5, dpi=150):
    """(cols x rows) INNER corners -> (cols+1) x (rows+1) squares."""
    W, H = _px(A4_CM[0], dpi), _px(A4_CM[1], dpi)
    page = np.full((H, W), 255, np.uint8)
    sq = _px(square_cm, dpi)
    nx, ny = rows + 1, cols + 1  # portrait: long side carries `cols`
    x0, y0 = (W - nx * sq) // 2, (H - ny * sq) // 2
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                page[y0 + j * sq:y0 + (j + 1) * sq, x0 + i * sq:x0 + (i + 1) * sq] = 0
    cv2.putText(page, f"Checkerboard {cols}x{rows} inner corners, square = {square_cm} cm (print at 100%)",
                (_px(1, dpi), _px(1, dpi)), cv2.FONT_HERSHEY_SIMPLEX, dpi / 150 * 0.45, 0, 1, cv2.LINE_AA)
    return page
