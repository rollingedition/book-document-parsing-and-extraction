"""Why free replies fail, by cause and class, for every text model with recorded replies. The 0.6B model opens each
reply with a think block, so its replies are stripped before parsing; the counts before and after show that the strip
is the only change. Cut-off replies are counted first, then parse failures, then rule breaks by the first field pydantic
reports. One broken 4B reply is printed in full, with the field it breaks and pydantic's message."""
from lib import decoding  # first: lib fixes the threads and seeds

docs = decoding.dev_docs()
for name in ("text-4b-free", "text-06b-free"):
    r = decoding.free_failures(docs, name)
    print(f"{name} replies: {r['replies']}")
    print(f"{name} with a think block: {r['think']}")  # the replies that differ once the think block is stripped
    print(f"{name} with a non-empty think block: {r['think_body']}")
    print(f"{name} read as JSON before stripping: {r['json_before']}")
    print(f"{name} read as JSON after stripping: {r['json_after']}")
    print(f"{name} valid: {r['valid']}")
    print(f"{name}, reached the token limit: {r['limit']}")
    print(f"{name}, cut off at the token limit but valid: {r['complete']}")
    print(f"{name}, cut off at the token limit but valid, IDs: {', '.join(r['whole']) or 'none'}")
    print(f"{name}, failed by cut-off: {r['cut_off']}")
    print(f"{name}, failed as not valid JSON: {r['not_json']}")
    print(f"{name}, failed on a rule: {r['rule']}")
    print(f"{name}, failed on a rule, on more than one field: {r['multi']}")
    for (cause, group), n in r["causes"]:
        print(f"{name}, {cause}, {group}: {n}")

# one broken reply, in full: the first 4B receipt whose first pydantic error is on discount
found = decoding.first_broken_reply(docs, "text-4b-free")  # None when no reply has that error
if found:
    print(f"broken reply, text-4b-free, {found[0]}, reply line: {found[1]}")
    print(f"broken reply, text-4b-free, {found[0]}, pydantic: {found[2]}")
