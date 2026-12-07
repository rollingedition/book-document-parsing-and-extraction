"""The current Docling pin, read from its recording (docling-current), against the previous pin's recorded output on the
same pages. The point rests on the count of documents whose export or Markdown differs. The sensitivity lines show that
the decision that fills the count catches one planted character in an export and one in its Markdown, so an equal
result means both parts were compared."""
import copy

from lib import recorded, upkeep  # lib first: threads and seeds are fixed before Docling loads

docs, pages, previous = upkeep.load_sample(10)  # the same 10-page sample the previous pin was recorded on


# The decision that fills the count: a document differs when a key of its export differs or its Markdown does.
def differs_from(export, recorded_export, markdown, recorded_markdown):
    keys = upkeep.differing_keys(export, recorded_export)
    return bool(keys or markdown != recorded_markdown)


print("documents in the sample:", len(docs))
print("pages in the sample:", pages)
print("live docling-slim:", recorded.manifest("docling-current")["docling"])  # the recorded pin's version
print("previous docling:", previous["docling"])

differs, elements, first = [], 0, None
for d in docs:
    new = upkeep.load_current(d["id"])  # the current pin's recorded export and Markdown
    old = upkeep.load_previous(d["id"])
    export, markdown = new["document"], new["markdown"]
    keys = upkeep.differing_keys(export, old["document"])
    same_markdown = markdown == old["markdown"]
    count = len(export["texts"]) + len(export["tables"]) + len(export["pictures"])
    elements += count
    print(f"{d['id']}: pages {len(export['pages'])}, elements {count}, "
          f"differing keys: {keys or 'none'}, markdown same: {same_markdown}")
    if first is None:
        first = (export, markdown, old)  # the first document, kept for the sensitivity check below
    if differs_from(export, old["document"], markdown, old["markdown"]):
        differs.append(d["id"])

# Sensitivity: one character planted in the first document's export, then in its Markdown. Each must be counted.
export0, markdown0, old0 = first
planted_export = copy.deepcopy(export0)
planted_export["texts"][0]["text"] = upkeep.alter(planted_export["texts"][0]["text"])
json_counted = differs_from(planted_export, old0["document"], markdown0, old0["markdown"])
markdown_counted = differs_from(export0, old0["document"], upkeep.alter(markdown0), old0["markdown"])
print("sensitivity, JSON change counted:", "yes" if json_counted else "no")
print("sensitivity, Markdown change counted:", "yes" if markdown_counted else "no")
assert json_counted and markdown_counted, "the decision missed a planted change"

print("elements in the sample, live:", elements)
print("documents with a difference:", len(differs))
