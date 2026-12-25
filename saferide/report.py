"""Writes a one-page HTML report that opens in any browser."""

from html import escape


def write_html(path, summary, pictures):
    s = summary
    value = "-" if s["corridor_risk_index"] is None else f"{s['corridor_risk_index']:.0f}<small>/100</small>"
    colour = {"HIGH": "#b42318", "MEDIUM": "#b54708", "LOW": "#067647"}.get(s["risk_band"], "#475467")
    share = "not measured" if s["share_with_pedestrians_on_road"] is None else f"{s['share_with_pedestrians_on_road']:.0%}"
    riders = "-" if s["average_riders_per_frame"] is None else s["average_riders_per_frame"]
    rows = "".join(f"<tr><td><b>{escape(a['action'])}</b></td><td>{escape(a['why'])}</td><td>{escape(a['cost'])}</td></tr>"
                   for a in s["suggested_actions"])
    warn = "".join(f"<li>{escape(w)}</li>" for w in s["warnings"])
    pics = "".join(f'<img src="{escape(p)}" alt="Checked frame">' for p in pictures)
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>SafeRide Vision report</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;color:#1d2939;max-width:1000px;margin:0 auto;padding:24px}}
h1{{margin:0}}.cards{{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}}.card{{flex:1 1 180px;border:1px solid #d0d5dd;border-radius:8px;padding:14px}}
.card b{{display:block;font-size:30px;line-height:1.2}}small{{font-size:16px;color:#667085}}table{{width:100%;border-collapse:collapse}}
td,th{{text-align:left;padding:10px;border-bottom:1px solid #eaecf0;vertical-align:top}}.warn{{background:#fffaeb;border:1px solid #fedf89;border-radius:8px;padding:8px 14px 8px 30px}}
.pics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px}}img{{width:100%;border-radius:6px}}</style>
<h1>{escape(s['site_name'])}</h1><p>SafeRide Vision site report</p>
<div class="cards"><div class="card"><b style="color:{colour}">{value}</b>Risk index: {escape(s['risk_band'])}</div>
<div class="card"><b>{share}</b>Frames with people on the road</div>
<div class="card"><b>{riders}</b>Riders per frame (average)</div>
<div class="card"><b>{s['frames_usable']}<small>/{s['frames_checked']}</small></b>Usable frames</div></div>
{f'<ul class="warn">{warn}</ul>' if warn else ''}
<h2>Suggested actions</h2><table><tr><th>Action</th><th>Why</th><th>Cost</th></tr>{rows}</table>
<h2>Checked frames</h2><div class="pics">{pics}</div>
<p>The index uses our own starting weights. It does not predict crashes. A road engineer must confirm every action at the site.</p>
<p>P Om Shiva and Chintha Hasa Sri, M.Tech CSE (2nd year), Pondicherry University.</p></html>""", encoding="utf-8")
