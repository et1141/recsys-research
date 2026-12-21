"""Case studies for the JEV features: real reviews, films at the ends of each scale, two readers.

Writes artifacts/case-studies.json. Every quote is checked against the stored review text, and
every score is read from the feature table; nothing is typed by hand except the choice of reviews.
User ids are never written.
"""

import html
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LOCAL = Path("/Users/adrianwalczak/Files/recsys-research/data/local")
DATA = LOCAL / "exp025-coldstart"
COLDSTART = HERE.parent / "coldstart/artifacts"

# axis -> (label, low pole, high pole, work column, preference column)
AXES = {
    "pace": ("Pace", "slow", "fast", "work_pace", "preference_pace"),
    "complexity": (
        "Complexity",
        "simple",
        "complex",
        "work_complexity",
        "preference_complexity",
    ),
    "intensity": (
        "Intensity",
        "calm",
        "intense",
        "work_sensation_intensity",
        "preference_intensity",
    ),
    "originality": (
        "Originality",
        "usual",
        "unusual",
        "work_originality",
        "preference_originality",
    ),
    "tone": ("Tone", "grim", "light", "work_tonal_levity", "preference_tonal_levity"),
    "character": (
        "Focus",
        "plot",
        "characters",
        "work_character_vs_plot",
        "preference_character_vs_plot",
    ),
    "erotic": (
        "Sensuality",
        "chaste",
        "erotic",
        "work_sexual_sensuality",
        "preference_sexual_sensuality",
    ),
    "warmth": (
        "Warmth",
        "abrasive",
        "warm",
        "work_character_warmth",
        "preference_character_warmth",
    ),
}

# Titles that the metadata files lack; taken from the review text or the product description.
TITLES = {
    ("movies", "B002ZG980U"): "Inception",
    ("movies", "B002VKE0XA"): "Paranormal Activity",
    ("movies", "B0034G4OUO"): "Faster",
    ("movies", "B003X82D1A"): "Wallander",
    ("movies", "B000MNP2K8"): "Casino Royale",
    ("movies", "B001IDZLCK"): "Twilight",
    ("movies", "B002ZG994U"): "The A-Team",
    ("books", "0451161351"): "Cujo (Stephen King)",
    ("books", "0064434168"): "Goodnight Moon",
    ("books", "0312675062"): "Two for the Dough",
    ("books", "0425162605"): "Fatal Terrain (Dale Brown)",
    ("books", "0425132625"): "Sky Masters (Dale Brown)",
    ("books", "0142501220"): "Spot, a lift-the-flap book",
    ("books", "0399155384"): "a spy thriller (title not in metadata)",
    ("books", "0688163866"): "a literary novel (title not in metadata)",
}

# Same work, same described property, opposite taste: (axis, [(domain, id, quote parts), ...]).
PAIRS = [
    (
        "pace",
        [
            (
                "movies",
                "619220",
                [
                    "one of the slowest most boring movies I've ever had to suffer through",
                    "I fell asleep twice",
                ],
            ),
            (
                "movies",
                "619879",
                [
                    "a detached masterpiece of escapism",
                    (
                        "you will fall in love with it. With everything. The characters. The story. "
                        'And the "slowness".'
                    ),
                ],
            ),
        ],
    ),
    (
        "complexity",
        [
            (
                "movies",
                "1305158",
                [
                    (
                        "Inside a dream, are they dreaming, or are they dreaming about dreaming? "
                        "Who gives a crap?"
                    )
                ],
            ),
            (
                "movies",
                "1305435",
                [
                    "I have seen it 3 times so far and still have questions",
                    (
                        "If you enjoy movies that make you think for days after viewing it then "
                        "this is the movie for you."
                    ),
                ],
            ),
        ],
    ),
    (
        "tone",
        [
            (
                "books",
                "910355",
                [
                    "This book is bleak and depressing.",
                    (
                        "There is no hope, no love, and no good character interaction. "
                        "Just doom and despair."
                    ),
                ],
            ),
            (
                "books",
                "910476",
                [
                    (
                        "it is very intense, invigorating and often times very depressing and extremely "
                        "solemn. A magnificent volume in the library of great fiction"
                    )
                ],
            ),
        ],
    ),
    (
        "character",
        [
            (
                "movies",
                "509543",
                [
                    "Too Much Blood and Guts",
                    "Do people actually like seeing such gore???",
                    "I thought the film would focus more on relationships",
                ],
            ),
            (
                "movies",
                "509750",
                [
                    (
                        "The action in this moive is so strong that you feel as though you are "
                        "right there with the troops fighting every step of the way."
                    )
                ],
            ),
        ],
    ),
    (
        "originality",
        [
            (
                "movies",
                "500818",
                [
                    "I found Punch Drunk Love to be too bizarre and random",
                    "akin to staring at a blank wall for 2 hours",
                ],
            ),
            (
                "movies",
                "500897",
                [
                    "I've never loved a movie like this before.",
                    "i've never been much into conventional movies",
                ],
            ),
        ],
    ),
    (
        "intensity",
        [
            (
                "movies",
                "1293562",
                ["I'm a wimp. I can't handle stuff like this anymore."],
            ),
            (
                "movies",
                "1293707",
                ["scared me half to death. I'm a big fan of these types of films"],
            ),
        ],
    ),
    (
        "erotic",
        [
            (
                "books",
                "2284692",
                [
                    "I read to expand my mind, not my libido.",
                    "Sex scenes should be the icing, not the whole cake.",
                ],
            ),
            (
                "books",
                "2284686",
                [
                    "Its a very good book for anyoe who loves a steamy romp with a witchy twist."
                ],
            ),
        ],
    ),
]

# One feature, reviews from the two ends of its scale: (heading, note, [(domain, id, column, quote parts)]).
FEATURES = [
    (
        "Pace",
        "",
        [
            (
                "movies",
                "1321877",
                "work_pace",
                [
                    (
                        "If your doctor tells you NOT to elevate your heart rate, DO NOT WATCH "
                        "this movie!"
                    )
                ],
            ),
            (
                "movies",
                "147950",
                "work_pace",
                [
                    "FAST, FAST, FAST PACED. HIGH SPEED CAR CHASES THROUGH THE WHOLE MOVIE."
                ],
            ),
            (
                "books",
                "4487480",
                "work_pace",
                ["This book moves so slowly it must have molasses in it somewhere."],
            ),
            (
                "movies",
                "637754",
                "preference_pace",
                [
                    (
                        "I love a long movie that is not rushed, wish they all were 3 hours "
                        "plus."
                    )
                ],
            ),
            (
                "books",
                "3337209",
                "preference_pace",
                [
                    (
                        "It's descriptive and therefore a slower pace. I like face-paced, "
                        "mainstream fiction that moves the plot forward with action."
                    )
                ],
            ),
        ],
    ),
    (
        "Family and children",
        "",
        [
            (
                "movies",
                "845683",
                "genre_children_family",
                [
                    (
                        "My daughter loves Dora the Explorer, so this dvd set saves "
                        "many a crabby day."
                    )
                ],
            ),
            (
                "movies",
                "870969",
                "genre_children_family",
                ["had to get this video for my little boy-he really loves Peppa Pig"],
            ),
            (
                "books",
                "715761",
                "genre_children_family",
                [
                    (
                        "The squeals that greet each opened flap makes these lift the "
                        "flap books a worthy splurge!"
                    )
                ],
            ),
        ],
    ),
    (
        "Horror and gore",
        (
            "Gore has no feature of its own: the violence question was not run. These reviews are found "
            "by the horror genre and by a taste for intense works."
        ),
        [
            (
                "movies",
                "1037851",
                "genre_horror_supernatural",
                ["horror is now only blood blood and torture"],
            ),
            (
                "books",
                "2583146",
                "genre_horror_supernatural",
                [
                    (
                        "read it with the lights on and the windows up. Man's "
                        "best friend has become your worst nightmare!"
                    )
                ],
            ),
            (
                "movies",
                "731258",
                "preference_intensity",
                [
                    "I consider muself as a GORE HOUND.",
                    "I have never seen what I just saw on this dvd.",
                ],
            ),
        ],
    ),
    (
        "Calm",
        "",
        [
            (
                "movies",
                "1078678",
                "preference_intensity",
                [
                    (
                        "no foul language, no nudity, no fast car chases, no bang, "
                        "bang. They are just so relaxing to watch"
                    )
                ],
            ),
            (
                "books",
                "505393",
                "work_sensation_intensity",
                [
                    (
                        "The words have a soothing rhythm and the rabbit's room gets "
                        "darker as one moves through the book."
                    )
                ],
            ),
        ],
    ),
    (
        "Tone",
        "",
        [
            (
                "books",
                "138036",
                "preference_tonal_levity",
                [
                    (
                        "Many times I just want a lighthearted romance with no deep "
                        "analysis or problems to weigh me down."
                    )
                ],
            ),
            (
                "movies",
                "1370236",
                "work_tonal_levity",
                [
                    (
                        "I feel like the baby seal after it's clubbed when watching. The "
                        "mood is relentlessly depressing"
                    )
                ],
            ),
        ],
    ),
    (
        "Originality",
        "",
        [
            (
                "movies",
                "687377",
                "preference_originality",
                [
                    (
                        "there are new and fresh ideas out there if Hollywood would "
                        "just stop making sequel after sequel"
                    )
                ],
            ),
            (
                "movies",
                "655566",
                "work_originality",
                ["I mean, bees suing people and falling in love with a girl??"],
            ),
            (
                "books",
                "2182623",
                "work_originality",
                ["The book reads like it was written by committee."],
            ),
        ],
    ),
    (
        "Complexity",
        "",
        [
            (
                "movies",
                "458558",
                "preference_complexity",
                [
                    (
                        "I've watched it dozens of times and still manage to find "
                        "something different each time that makes me love it more."
                    )
                ],
            ),
            (
                "movies",
                "1310533",
                "preference_complexity",
                [
                    (
                        "The movie was too complicated to follow. If there is a "
                        "second movie, I hope that it is simpler"
                    )
                ],
            ),
        ],
    ),
    (
        "Focus: plot or characters",
        "",
        [
            (
                "movies",
                "32655",
                "preference_character_vs_plot",
                [
                    (
                        "This movie does what others don't, and that's focus on "
                        "character rather than sex or violence."
                    )
                ],
            ),
            (
                "movies",
                "1039528",
                "preference_character_vs_plot",
                [
                    (
                        "if they had more action and less talking this movie "
                        "would be very good."
                    )
                ],
            ),
        ],
    ),
    (
        "Warmth",
        "",
        [
            (
                "movies",
                "707181",
                "work_character_warmth",
                [
                    (
                        "It's about kind, happy people who love each other. What more "
                        "could anyone possibly want in a film?"
                    )
                ],
            ),
            (
                "movies",
                "140503",
                "work_character_warmth",
                ["Not even one single likable character in the entire movie."],
            ),
        ],
    ),
]

# Clear or likely misreadings: (domain, id, column, quote parts, what went wrong).
ERRORS = [
    (
        "movies",
        "567453",
        "work_sensation_intensity",
        ["Agony, pure agony! One of the most painful films I've ever seen!"],
        "The film is bad, not intense. The model took the insult literally.",
    ),
    (
        "movies",
        "1008971",
        "work_pace",
        ["These may be basic moves but the pace is much too fast."],
        "Pace of an exercise video, not of a story.",
    ),
    (
        "movies",
        "B25",
        "preference_character_warmth",
        ["that little kid drives me nuts"],
        "One annoying character became a wish for warm characters.",
    ),
    (
        "books",
        "B03",
        "preference_sexual_sensuality",
        ["With Joe Morelli as a sexy supporting character"],
        'One word ("sexy") became a taste for erotic books.',
    ),
]

# row in test-all-lists.npz -> Books reviews to quote. Chosen by hand among the 11 TEST users with 5-25 Books
# reviews and at least two hits for nn_all where Books CF and popularity have none.
READERS = {
    1973: [
        (
            "2256499",
            [
                "the Chinese are going to invade Taiwan",
                (
                    "Join Patrick McLanahan, Brad Elliot, and Jon Masters "
                    "in this exciting book to defeat the Chinese War Machine."
                ),
            ],
        ),
        (
            "2250651",
            [
                "He is to fly his brand new, B-2A Spirit Stealth Bomber, over to the Philippines",
                "Go out and get this book and all of the Dale Brown books.",
            ],
        ),
    ],
    929: [
        ("5248326", ["I enjoyed this book as I have for all the P and P sequels."]),
        (
            "5385383",
            [
                "thought the author took a great twist to getting Darcy and Elizabeth together"
            ],
        ),
    ],
}
NOT_FILMS = r"WWE|WWF|ECW|Wrestle|Jeff Dunham|Blue Collar|Yoga|Workout|Shred|LeapFrog|Season|Collection|Serial Exp"


def clean_title(title):
    title = re.sub(r"\s*[\[(].*?[\])]", "", title)
    title = re.sub(r"\s+(VHS|DVD|Theatrical Release|Collectors Edition)$", "", title)
    return re.sub(r"^(.*), The$", r"The \1", title).strip()


def load_texts(rows):
    """rows: frame with shard, domain, review_id. Return {(domain, review_id): text}. Ids repeat across domains."""

    def one(group):
        (shard, domain), ids = group[0], set(group[1].review_id)
        out = {}
        for base in ("exp025", "exp025-extra"):
            path = LOCAL / base / "reviews" / f"{shard}.jsonl"
            if path.exists():
                with path.open() as f:
                    for line in f:
                        r = json.loads(line)
                        if r["review_id"] in ids:
                            out[domain, r["review_id"]] = " ".join(
                                html.unescape(r["text"]).split()
                            )
        return out

    texts = {}
    with ThreadPoolExecutor(8) as pool:
        for part in pool.map(one, list(rows.groupby(["shard", "domain"]))):
            texts.update(part)
    return texts


def film_ends(d, titles, k=6):
    """Films at the two ends of each work scale, from the independent film reviewers only."""
    film = d[d.split == "film"]
    out = {}
    for axis, (_, _, _, work, _) in AXES.items():
        s = film[film[f"known_{work}"] > 0.5]
        g = (s[work] / s[f"known_{work}"]).groupby(s["item"]).agg(["mean", "size"])
        g = g[g["size"] >= 40].copy()
        g["title"] = [clean_title(titles.get(("movies", i), "")) for i in g.index]
        g = (
            g[(g.title != "") & ~g.title.str.contains(NOT_FILMS)]
            .sort_values("mean")
            .drop_duplicates("title")
        )
        row = lambda x: [
            {"title": r.title, "score": round(float(r["mean"]), 2), "n": int(r["size"])}
            for _, r in x.iterrows()
        ]
        out[axis] = {
            "films": len(g),
            "low": row(g.head(k)),
            "high": row(g.tail(k).iloc[::-1]),
        }
    return out


def main():
    d = pd.read_parquet(DATA / "reviews.parquet")
    t = pd.read_parquet(DATA / "titles.parquet").drop_duplicates(["domain", "item"])
    titles = {
        **dict(zip(zip(t.domain, t["item"], strict=False), t.title, strict=False)),
        **TITLES,
    }
    sample = json.loads((HERE / "artifacts/blind-check.json").read_text())["reviews"]
    blind = {f"B{i:02d}": r["review_id"] for i, r in enumerate(sample)}

    keys = [(q[0], q[1]) for _, qs in PAIRS for q in qs] + [
        (q[0], q[1]) for _, _, qs in FEATURES for q in qs
    ]
    keys += [(q[0], blind.get(q[1], q[1])) for q in ERRORS] + [
        ("books", i) for qs in READERS.values() for i, _ in qs
    ]
    d["key"] = list(zip(d.domain, d.review_id, strict=False))
    rows = d[d.key.isin(set(keys))].set_index("key")
    texts = load_texts(rows[["shard", "domain", "review_id"]])

    def quote(domain, rid, parts, **columns):
        r, text = rows.loc[[(domain, rid)]].iloc[0], texts[domain, rid]
        for p in parts:
            assert p in text, f"{domain} {rid}: quote not in review: {p!r}"
        title = clean_title(titles.get((domain, r["item"]), "title not in metadata"))
        return {
            "domain": domain,
            "review_id": rid,
            "title": title,
            "stars": int(r.rating),
            "quote": " … ".join(parts),
            **{name: round(float(r[c]), 2) for name, c in columns.items()},
        }

    pairs = []
    for axis, qs in PAIRS:
        two = [
            quote(dom, rid, parts, work=AXES[axis][3], preference=AXES[axis][4])
            for dom, rid, parts in qs
        ]
        assert (
            two[0]["title"] == two[1]["title"] and two[0]["work"] * two[1]["work"] > 0
        )
        assert two[0]["preference"] * two[1]["preference"] < 0
        pairs.append({"axis": axis, "reviews": two})
    features = [
        {
            "feature": name,
            "note": note,
            "reviews": [
                {**quote(dom, rid, parts, score=c), "column": c}
                for dom, rid, c, parts in qs
            ],
        }
        for name, note, qs in FEATURES
    ]
    errors = [
        {**quote(dom, blind.get(rid, rid), parts, score=c), "column": c, "why": why}
        for dom, rid, c, parts, why in ERRORS
    ]

    lists, per_user = (
        np.load(COLDSTART / "test-all-lists.npz", allow_pickle=True),
        pd.read_parquet(COLDSTART / "test-all-peruser.parquet").set_index("user"),
    )
    seen = pd.read_parquet(DATA / "movies_ratings.parquet", columns=["user", "item"])
    cols = [c for c in d if c.startswith("genre_")] + [a[4] for a in AXES.values()]
    prof = d[(d.split == "test") & (d.domain == "books")].groupby("user")[cols].mean()
    z = (prof - prof.mean()) / prof.std()
    readers = []
    for i, qs in READERS.items():
        u = lists["user"][i]
        own, order = (
            set(seen.loc[seen.user == u, "item"]),
            z.loc[u].sort_values(ascending=False),
        )
        readers.append(
            {
                "n_books": int(per_user.loc[u, "n_books"]),
                "n_films": int(per_user.loc[u, "n_targets"]),
                "above_average": {
                    k: round(float(v), 1) for k, v in order.head(3).items()
                },
                "below_average": {
                    k: round(float(v), 1) for k, v in order.tail(2).items()
                },
                "books": [quote("books", r, parts) for r, parts in qs],
                "recommended": [
                    {
                        "title": clean_title(titles.get(("movies", a), a)),
                        "hit": a in own,
                    }
                    for a in lists["nn_all"][i]
                ],
            }
        )
    hit_rate = {
        m: round(float(per_user[f"hr:{m}"].mean()), 4)
        for m in ("nn_all", "cf_books", "pop")
    }
    out = {
        "pairs": pairs,
        "features": features,
        "errors": errors,
        "film_ends": film_ends(d, titles),
        "readers": readers,
        "test_hit_rate_at_10": hit_rate,
    }
    (HERE / "artifacts/case-studies.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False)
    )
    for name in ("pairs", "features", "errors"):
        print(json.dumps(out[name], ensure_ascii=False)[:6000])
    print(json.dumps(readers, ensure_ascii=False, indent=1)[:5000], hit_rate)
    for a, e in out["film_ends"].items():
        print(
            a,
            e["films"],
            [x["title"] for x in e["low"]],
            [x["title"] for x in e["high"]],
        )


if __name__ == "__main__":
    main()
