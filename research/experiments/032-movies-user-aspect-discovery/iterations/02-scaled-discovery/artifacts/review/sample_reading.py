"""Fixed-seed sample for the reading check: 12 known preferences and 8 known work answers per selected axis."""
from score import *
import re, sys

texts = {}
for p in sorted((DATA / "exp032-i2/reviews").glob("*.jsonl")):
    for line in p.read_text().splitlines():
        r = json.loads(line); texts[str(r["review_id"])] = r["text"]
key = json.loads((D / "artifacts/audit_key.json").read_text())
audit_ids = {v["review_id"] for v in key.values()}
sel = pd.read_csv(D / "artifacts/pilot/selected.csv").slug.tolist()
KW = dict(star_driven=r"star|actor|actress|cast|fan of|performance", foreign_authenticity=r"foreign|subtitl|dubb|american|british|japan|french|chinese|hollywood|culture",
    art_house_form=r"art|style|cinematograph|conventional|straightforward|experimental|surreal|simple|story", informational_value=r"learn|inform|teach|history|fact|educat|document|entertain|lecture",
    slapstick=r"slapstick|wit|gag|physical|funny|humor|comedy|dialog|pratfall", director_loyalty=r"direct|film ?maker|hitchcock|spielberg|his (other|films|work)|her films",
    black_and_white=r"black|b&w|b/w|colou?r", period_immersion=r"period|era|century|18\d\d|19\d\d|past|modern|today|time|history|costume",
    direct_footage=r"interview|footage|concert|perform|narrat|document|commentar", mythic_hero=r"hero|vulnerab|tough|invincib|character|bond|strong|weak|human",
    faith_affirmation=r"god|faith|christ|relig|church|bible|jesus|spirit|preach", music_prominence=r"music|score|song|soundtrack|sing",
    genre_purity=r"genre|comedy|drama|horror|thriller|action|romance|mix|blend|western", nostalgia_attachment=r"child|kid|remember|memor|nostalg|grew up|growing up|years ago|young",
    role_reinvention=r"role|usual|type|cast|play|different|never seen|character")
pos = {r: i for i, r in enumerate(man.review_id)}
rng = np.random.default_rng(20261224)
items_ = []
for s in sel:
    for side, k in (("preference", 12), ("work", 8)):
        v = V[f"{side}_{s}"].to_numpy()
        pool = [i for i in np.flatnonzero(np.isfinite(v)) if man.review_id.iat[i] not in audit_ids]
        for i in rng.choice(pool, k, replace=False):
            opts, P = PROBS[f"{side}_{s}"]
            top = max((o for o in opts if o != "unknown"), key=lambda o: P[i, opts.index(o)])
            items_.append(dict(slug=s, side=side, review_id=man.review_id.iat[i], value=round(float(v[i]), 2), top=top,
                               known=round(float(1 - P[i, opts.index("unknown")]), 2), stars=int(man.rating.iat[i]), item=man.item.iat[i]))
pd.DataFrame(items_).to_csv(REV / "reading_sample.csv", index=False)

def show(t, s, limit=900):
    t = re.sub(r"\s+", " ", t)
    if len(t) <= limit: return t
    head, tail = t[:400], t[-200:]
    hits = [x.strip() for x in re.split(r"(?<=[.!?]) ", t[400:-200]) if re.search(KW[s], x, re.I)]
    return head + " […] " + " | ".join(hits)[:800] + " […] " + tail

if __name__ == "__main__":
    for s in sys.argv[1:]:
        for n, x in enumerate(r for r in items_ if r["slug"] == s):
            print(f"\n[{s} {x['side'][:4]} {n+1}] {x['top']} v={x['value']} k={x['known']} {x['stars']}* id={x['review_id']}\n{show(texts[x['review_id']], s)}")
