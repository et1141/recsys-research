# Blind reading check (one fresh subagent per batch)

Each item in the batch has a review text, a question about the reviewer's taste, and one answer that somebody gave. Judge only whether the review text supports that answer.

Give one verdict per item:

- `supported`: a phrase in the review praises, criticizes or requests this property, and its direction agrees with the answer. A reaction to this one film is enough: "too slow for me" supports a wish for faster films. The reviewer does not have to state a general rule.
- `wrong_direction`: such a phrase exists, but it points to another answer.
- `not_supported`: no such phrase. General praise or blame of the whole film, a plain description, or the mere name of a person or theme is not enough.

Read every review in full. Judge each item on its own. Do not guess how the answers were made, and do not look for a pattern by question. Every `supported` and `wrong_direction` verdict needs a short verbatim quote from the text. For `not_supported` use an empty quote.

Write JSON: `{"labels": [{"item_id": "...", "verdict": "...", "quote": "..."}]}` with every item of the batch exactly once. Do not use a script to choose verdicts.
