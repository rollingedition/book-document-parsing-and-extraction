"""What each route costs per page, from the timing pass: the median seconds, prompt tokens and completion tokens per page
for each class a route reads, the image tokens for the vision route, and the router's seconds per page on the dev mix.
Seconds count model calls only: reading the file (OCR, Docling) is not in the timing pass."""
from lib import choose, recorded, routes  # first: lib fixes the threads and seeds before any numerical library loads

machine = recorded.manifest(choose.TIMING)["machine"]
print(f"machine: {machine['vcpus']} vCPUs, {machine['threads']} threads")
print("seconds count model calls only; reading the file (OCR, Docling) is not in the timing pass")
docs, dev = choose.dev_scores()
choice = routes.best_by_class(dev, docs)
for route, (_, classes) in routes.ROUTES.items():
    for cls in classes:
        c = choose.cost(route, cls, docs)
        print(f"{route}, {cls}, documents timed: {c['n']}")
        print(f"{route}, {cls}, median seconds per page: {choose.fixed(c['seconds'])}")
        print(f"{route}, {cls}, median prompt tokens per page: {choose.fixed(c['prompt'], 1)}")
        print(f"{route}, {cls}, median completion tokens per page: {choose.fixed(c['completion'], 1)}")
        if c["image"] is not None:
            print(f"{route}, {cls}, median image tokens per page: {choose.fixed(c['image'], 1)}")
mix = {cls: choose.cost(choice[cls], cls, docs) for cls in routes.CLASSES}  # the router's route for each class
for cls in routes.CLASSES:
    print(f"router, {cls}, route {choice[cls]}, median seconds per page: {choose.fixed(mix[cls]['seconds'])}")
weighted = sum(sum(routes.doc_class(d) == cls for d in docs) * mix[cls]["seconds"] for cls in routes.CLASSES) / len(docs)
print(f"router, dev-weighted mean seconds per page, over {len(docs)} documents: {choose.fixed(weighted)}")
