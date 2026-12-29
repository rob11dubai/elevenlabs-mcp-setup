"""Group Whisper word timings into short caption cards (style A highlight sweep)."""
import json, sys

words = json.load(open(sys.argv[1]))
SKIP = [(14.3, 16.87)]  # title card already shows the words on screen
caps, cur = [], []

def flush():
    if cur:
        caps.append({"start": max(0, cur[0]["s"] - 0.05), "end": cur[-1]["e"] + 0.25, "words": list(cur)})
        cur.clear()

for i, w in enumerate(words):
    if any(a <= w["s"] < b for a, b in SKIP):
        flush()
        continue
    if cur and (w["s"] - cur[-1]["e"] > 0.45 or len(cur) >= 7):
        flush()
    cur.append(w)
    if w["w"][-1:] in ".?!," and len(cur) > 2:
        flush()
flush()

# no overlap: each card ends when the next starts
for a, b in zip(caps, caps[1:]):
    a["end"] = min(a["end"], b["start"])
json.dump(caps, open(sys.argv[2], "w"), indent=1)
print(len(caps), "caption cards")
for c in caps:
    print(f'{c["start"]:6.2f}-{c["end"]:6.2f}', " ".join(w["w"] for w in c["words"]))
