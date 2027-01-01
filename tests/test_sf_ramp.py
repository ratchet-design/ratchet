"""SF colour ramp: one definition (console/static/sf-ramp.js) used by pics.py and the 3D viewer. Self-check: python tests/test_sf_ramp.py"""
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pics

STATIC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "console", "static")


def lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def test_sf_top_colour_is_light_and_pics_and_viewer_agree():
    stops = pics.SF_RAMP["stops"]
    assert lum(stops[-1]) > 0.25, f"SF top colour {stops[-1]} is too dark (relative luminance {lum(stops[-1]):.2f})"
    assert all(lum(s) > 0.1 for s in stops), "no stop of the SF ramp may be near-black"
    assert all(lum(a) < lum(b) for a, b in zip(stops, stops[1:])), "every stop is lighter than the one before: the order must also show in grey"
    low, top = pics.SF_CMAP(0.0), pics.SF_CMAP(1.0)
    assert lum("#%02x%02x%02x" % tuple(round(x * 255) for x in top[:3])) > 0.25 and low[0] > low[1] > low[2]  # hot end is red-orange, top is the light moss
    for i, h in enumerate(stops):  # the colormap passes through every stop (matplotlib's 256-step table: one level of rounding)
        got = [round(x * 255) for x in pics.SF_CMAP(i / (len(stops) - 1))[:3]]
        assert all(abs(g - int(h[k:k + 2], 16)) <= 1 for g, k in zip(got, (1, 3, 5))), (h, got)
    src = open(os.path.join(STATIC, "studio", "view", "colours.js"), encoding="utf-8").read()  # Studio's model and legend use the same colours as the pictures
    assert "export const SF = [%s]" % ", ".join(f"'{s}'" for s in stops) in src
    out = subprocess.run(["node", "--input-type=module", "-e", "import {SF_RAMP} from './sf-ramp.js'; console.log(JSON.stringify(SF_RAMP))"], cwd=STATIC, capture_output=True, text=True, check=True).stdout
    import json
    ramp = json.loads(out)
    assert ramp == pics.SF_RAMP


if __name__ == "__main__":
    test_sf_top_colour_is_light_and_pics_and_viewer_agree(); print("ok")
