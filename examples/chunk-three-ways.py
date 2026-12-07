"""Every recorded research page is cut into five kinds of unit, and each unit keeps its document, page and box: the kept
page and box lines show that."""
from lib import chunks, pages, retrieval  # first: lib fixes the threads and seeds before Docling and the tokenizer load
from statistics import median

PLACEHOLDER = "\n| - |\n"  # the line a table split across hybrid chunks puts between its pieces

found, manifest, units = retrieval.built_units()  # every recorded page: the count is printed, never assumed
withheld = list(pages.withheld().values())  # the pages the sample left out under D-007, one row each
print("pages recorded:", len(found))
print("pages left out, withheld:", len(withheld))
for s in ("report", "deck"):
    print(f"pages left out, withheld, set {s}: {sum(row['set'] == s for row in withheld)}")
# The recording's own counts: the sample's pages and the pages it dropped, as its manifest names them.
assert len(found) == manifest["pages"] == len(pages.pages())
assert len(withheld) == manifest["withheld"]["pages_dropped"]

kept_all = made_all = 0
for kind in chunks.KINDS:
    made = units[kind]
    kept = [u for u in made if u.box is not None and u.page >= 0]  # a unit that names its page and has a box
    print(f"units {kind}: {len(made)}")
    print(f"median tokens {kind}: {median(u.tokens for u in made):.1f}")
    print(f"units over {chunks.MAX_TOKENS} tokens {kind}: {sum(u.tokens > chunks.MAX_TOKENS for u in made)}")
    print(f"kept page and box {kind}: {len(kept)} of {len(made)}")
    kept_all += len(kept)
    made_all += len(made)
print(f"kept page and box, all kinds: {kept_all} of {made_all}")

# The counts are the recording's: the encoder saw these units, so the units here must be the recorded ones.
assert {kind: len(units[kind]) for kind in manifest["units_by_kind"]} == manifest["units_by_kind"]
print("units match the recording's manifest: 4 of 4 kinds")
# A table split across hybrid chunks: the pieces after the first repeat the table's header, so each names its columns.
split = [u for u in units["hybrid"] if PLACEHOLDER in u.text]
print(f"hybrid chunks with table rows: {len(split)}")
print(f"a table piece: {split[0].text.split(PLACEHOLDER)[1][:100]}")  # [1]: the piece after the first placeholder
# Each unit's text hashes to the SHA-256 that the recording kept for it, so the units are the same text.
matched, recorded, rebuilt = retrieval.hash_check(units, manifest["units_by_kind"])
assert matched == recorded == rebuilt
print(f"recorded units matching their hash: {matched} of {recorded}")
# The chunker keeps its own limit: no hybrid chunk is longer than MAX_TOKENS.
assert all(u.tokens <= chunks.MAX_TOKENS for u in units["hybrid"])
print("pages with elements but no hybrid chunk:",
      len(retrieval.page_keys(units, "element") - retrieval.page_keys(units, "hybrid")))
