"""Build report.html (one file, pictures inside) from the figures and the JSON results."""

import base64
import html
import json
from pathlib import Path

from case_studies import AXES

HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE / "artifacts/case-studies.json").read_text())
BLIND = json.loads((HERE / "artifacts/blind-check.json").read_text())["summary"]
TEXT = json.loads(
    (HERE / "report-text.json").read_text()
)  # captions: written by hand after reading the figures
POLES = {c: (name, low, high) for name, low, high, *cols in AXES.values() for c in cols}
e = html.escape


def pretty(column):
    if column.startswith("genre_"):
        return column[6:].replace("_", " ")
    _name, low, high = POLES[column]
    return f"{'likes' if column.startswith('preference') else 'work'}: {low} → {high}"


def bar(value, label, low, high):
    """Scale from -1 to +1 with a filled part from 0 to the value."""
    left, width = (50 + 50 * value, -50 * value) if value < 0 else (50, 50 * value)
    colour = "#f47230" if value < 0 else "#257de0"
    return (
        f'<div class="bar"><span class="lab">{e(label)}</span><span class="pole r">{e(low)}</span>'
        f'<span class="track"><i style="left:{left:.0f}%;width:{width:.0f}%;background:{colour}"></i><b></b></span>'
        f'<span class="pole">{e(high)}</span><span class="num">{value:+.2f}</span></div>'
    )


def share(value, label):
    return (
        f'<div class="bar"><span class="lab">genre</span><span class="pole r"></span><span class="track">'
        f'<i style="left:0;width:{100 * value:.0f}%;background:#00b894"></i></span>'
        f'<span class="pole">{e(label)}</span><span class="num">{value:.2f}</span></div>'
    )


def card(r, bars):
    stars = "★" * r["stars"] + "☆" * (5 - r["stars"])
    return (
        f'<div class="card"><div class="top"><span class="stars">{stars}</span> <b>{e(r["title"])}</b> '
        f'<span class="kind">{"book" if r["domain"] == "books" else "film"}</span></div>'
        f"<blockquote>“{e(r['quote'])}”</blockquote>{bars}</div>"
    )


def score_bar(r):
    c, v = r["column"], r["score"]
    if c.startswith("genre_"):
        return share(v, pretty(c))
    _, low, high = POLES[c]
    return bar(
        v, "reader likes" if c.startswith("preference") else "the work is", low, high
    )


def pairs():
    out = []
    for p in CASES["pairs"]:
        name, low, high = AXES[p["axis"]][:3]
        cards = "".join(
            card(
                r,
                bar(r["work"], "the work is", low, high)
                + bar(r["preference"], "reader likes", low, high),
            )
            for r in p["reviews"]
        )
        out.append(
            f'<h3>{e(name)}: {e(p["reviews"][0]["title"])}</h3><div class="grid">{cards}</div>'
        )
    return "".join(out)


def features():
    return "".join(
        f"<h3>{e(f['feature'])}</h3>"
        + (f'<p class="note">{e(f["note"])}</p>' if f["note"] else "")
        + '<div class="grid">'
        + "".join(card(r, score_bar(r)) for r in f["reviews"])
        + "</div>"
        for f in CASES["features"]
    )


def ends():
    rows = ""
    for axis, x in CASES["film_ends"].items():
        name, low, high = AXES[axis][:3]
        rows += (
            f"<tr><th>{e(name)}</th><td><em>{e(low)}</em><br>{e(', '.join(f['title'] for f in x['low']))}</td>"
            f"<td><em>{e(high)}</em><br>{e(', '.join(f['title'] for f in x['high']))}</td></tr>"
        )
    return f"<table>{rows}</table>"


def readers():
    out = []
    for i, r in enumerate(CASES["readers"]):
        up = ", ".join(
            pretty(c) if c.startswith("genre_") else f"taste for {POLES[c][2]} works"
            for c in r["above_average"]
        )
        down = ", ".join(
            pretty(c) if c.startswith("genre_") else f"taste for {POLES[c][2]}"
            for c in r["below_average"]
        )
        films = "".join(
            f'<li class="{"hit" if f["hit"] else ""}">{e(f["title"])}{" ✓" if f["hit"] else ""}</li>'
            for f in r["recommended"]
        )
        out.append(
            f"<h3>Reader {'AB'[i]}: {r['n_books']} Books reviews, {r['n_films']} hidden films</h3>"
            f'<div class="grid">{"".join(card(b, "") for b in r["books"])}</div>'
            f"<p><b>Profile, above the average reader:</b> {e(up)}. <b>Below:</b> {e(down)}.</p>"
            f"<p><b>Top 10 films recommended from the Books profile</b> (✓ = the reader really reviewed it):</p>"
            f'<ol class="films">{films}</ol>'
        )
    return "".join(out)


def figures():
    out = ""
    for f in TEXT["figures"]:
        data = base64.b64encode((HERE / "figures" / f["file"]).read_bytes()).decode()
        out += f'<img alt="{e(f["title"])}" src="data:image/png;base64,{data}"><p class="says">{e(f["says"])}</p>'
    return out


CSS = """
body{font:17px/1.55 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#222;background:#fff;margin:0 auto;
max-width:1080px;padding:32px 24px 80px}h1{font-size:32px;line-height:1.2;margin:0 0 8px}h2{font-size:25px;margin:56px 0 8px;
padding-top:18px;border-top:2px solid #ddd}h3{font-size:19px;margin:30px 0 8px}p{margin:8px 0;max-width:820px}
.note,.sub{color:#666}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px}
.card{border:1px solid #ddd;border-radius:8px;padding:14px 16px}.stars{color:#e0a100;letter-spacing:1px}.kind{color:#777;
font-size:14px}blockquote{margin:8px 0 12px;font-size:18px;line-height:1.45}.bar{display:grid;
grid-template-columns:92px 88px 1fr 92px 46px;gap:8px;align-items:center;font-size:14px;color:#555;margin-top:4px}
.r{text-align:right}.num{text-align:right;color:#222}.track{position:relative;height:10px;background:#eee;border-radius:5px;
overflow:hidden}.track i{position:absolute;top:0;bottom:0}.track b{position:absolute;left:50%;top:0;bottom:0;width:1px;
background:#999}table{border-collapse:collapse;width:100%;font-size:16px}th,td{text-align:left;vertical-align:top;
padding:10px 12px;border-bottom:1px solid #ddd}th{width:170px}em{color:#777;font-style:normal;font-size:14px}img{width:100%;
margin:28px 0 4px}.says{margin-bottom:36px}.films{columns:2;padding-left:26px;max-width:820px}.hit{font-weight:700;color:#00805f}li{margin:3px 0}
@media(max-width:480px){.grid{grid-template-columns:1fr}.bar{grid-template-columns:80px 1fr 44px}.pole{display:none}}
"""


def main():
    b = BLIND
    n = CASES["test_hit_rate_at_10"]
    check = (
        f"An AI assistant (Claude) judged {b['stated_n'] + b['unknown_n']} random short reviews before it saw the model answers. When the model "
        f"stated a clear taste, the text supported it in {b['stated_same_pole']} of {b['stated_n']} cases "
        f"({100 * b['stated_same_pole'] / b['stated_n']:.0f}%). In the other {b['stated_no_evidence_in_text']} the text "
        f"gave no clear evidence. The model never gave the opposite taste. When it answered “unknown”, the text also "
        f"gave no evidence in "
        f"{b['unknown_confirmed']} of {b['unknown_n']} cases. This is a first check with one rater who is not a "
        f"person. It is not a validation study."
    )
    lucky = (
        f"These two readers are chosen successes. On all 2,000 TEST readers, the profile method puts at least one correct "
        f"film in the top 10 for {100 * n['nn_all']:.1f}% of them (neighbours by shared books: "
        f"{100 * n['cf_books']:.1f}%, popularity: {100 * n['pop']:.1f}%). "
        f"On NDCG@10 the profile method beats popularity but does not beat neighbours by shared books "
        f"(see ../coldstart/README.md)."
    )
    errors = (
        '<div class="grid">'
        + "".join(
            card(r, score_bar(r) + f'<p class="note">{e(r["why"])}</p>')
            for r in CASES["errors"]
        )
        + "</div>"
    )
    limits = "<ul>" + "".join(f"<li>{e(x)}</li>" for x in TEXT["limits"]) + "</ul>"
    body = f"""<h1>{e(TEXT["title"])}</h1><p class="sub">{e(TEXT["subtitle"])}</p>
<ul>{"".join(f"<li>{e(x)}</li>" for x in TEXT["main"])}</ul>
<h2>1. Same work, opposite taste</h2><p>{e(TEXT["pairs"])}</p>{pairs()}
<h2>2. Films at the two ends of each scale</h2><p>{e(TEXT["ends"])}</p>{ends()}
<h2>3. Reviews with extreme scores</h2><p>{e(TEXT["features"])}</p>{features()}
<h2>4. The full data in figures</h2>{figures()}
<h2>5. From Books reviews to films: two readers</h2><p>{e(lucky)}</p>{readers()}
<h2>6. Where the features fail</h2><p>{e(check)}</p>{errors}{limits}"""
    page = (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width,initial-scale=1"><title>{e(TEXT["title"])}</title><style>{CSS}</style></head>'
        f"<body>{body}</body></html>"
    )
    (HERE / "report.html").write_text(page)
    print("report.html", round(len(page) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
