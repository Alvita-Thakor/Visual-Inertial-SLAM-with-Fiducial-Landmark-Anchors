"""
Generate printable ArUco markers (DICT_4X4_50) and a calibration checkerboard as
an exact-scale A4 PDF.

    python tools/generate_markers_pdf.py                    # IDs 0-7, 15 cm, one per page
    python tools/generate_markers_pdf.py --ids 0-9 --size 10 --out markers.pdf

Print at 100 % ("actual size", NOT "fit to page") and measure the black square
with a ruler; enter that value as "marker size" in the app.
"""
import argparse
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.core.markers import checkerboard_page, marker_sheet  # noqa: E402


def write_pdf(pages, dpi, path):
    """Minimal PDF writer: one zlib-compressed 8-bit grayscale image per page, page
    size = image size / dpi, so the printout is exactly to scale (no Pillow needed)."""
    NL = b"\n"
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", None]
    kids = []
    for img in pages:
        h, w = img.shape
        wpt, hpt = w / dpi * 72.0, h / dpi * 72.0
        data = zlib.compress(img.tobytes(), 9)
        im_id = len(objs) + 1
        objs.append(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceGray "
                    b"/BitsPerComponent 8 /Filter /FlateDecode /Length %d >>" % (w, h, len(data))
                    + NL + b"stream" + NL + data + NL + b"endstream")
        content = b"q %.3f 0 0 %.3f 0 0 cm /Im0 Do Q" % (wpt, hpt)
        objs.append(b"<< /Length %d >>" % len(content) + NL + b"stream" + NL + content + NL + b"endstream")
        objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.3f %.3f] "
                    b"/Resources << /XObject << /Im0 %d 0 R >> >> /Contents %d 0 R >>"
                    % (wpt, hpt, im_id, im_id + 1))
        kids.append(len(objs))
    objs[1] = b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % k for k in kids) + b"] /Count %d >>" % len(kids)
    out, offs = bytearray(b"%PDF-1.4" + NL), []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj" % i + NL + o + NL + b"endobj" + NL
    xref = len(out)
    out += b"xref" + NL + b"0 %d" % (len(objs) + 1) + NL + b"0000000000 65535 f " + NL
    out += b"".join(b"%010d 00000 n " % o + NL for o in offs)
    out += b"trailer" + NL + b"<< /Size %d /Root 1 0 R >>" % (len(objs) + 1) + NL
    out += b"startxref" + NL + b"%d" % xref + NL + b"%%EOF" + NL
    Path(path).write_bytes(bytes(out))


def parse_ids(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="0-7")
    ap.add_argument("--size", type=float, default=15.0, help="black-square edge in cm")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--out", default="aruco_markers.pdf")
    args = ap.parse_args()
    pages = marker_sheet(parse_ids(args.ids), dpi=args.dpi, size_cm=args.size)
    pages.append(checkerboard_page(dpi=args.dpi))
    write_pdf(pages, args.dpi, args.out)
    print(f"wrote {args.out} ({len(pages)} A4 pages at exact scale, {args.dpi} dpi)")


if __name__ == "__main__":
    main()
