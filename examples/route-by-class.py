"""Each field's right count per class and route on the dev documents: descriptive, with the count of documents beside every
figure and no interval. The per-field tables do not name a winner; the paired intervals in route-scoreboard do, and only
for document accuracy. A field counts right on a document only when the reply is valid and the value matches the truth,
so an invalid reply counts wrong on every field, as chapter 2 counts it."""
from lib import routes  # first: lib fixes the threads and seeds before any numerical library loads

docs = routes.dev_docs()
by_id = {d["id"]: d for d in docs}

for cls in routes.CLASSES:
    ids = [d["id"] for d in docs if routes.doc_class(by_id[d["id"]]) == cls]
    print(f"{cls}, dev documents: {len(ids)}")
    for route in routes.ROUTES:
        scored = routes.scores(route, docs)
        here = {d: scored[d] for d in ids if d in scored}
        if not here:
            continue  # the route does not read this class
        n = len(here)
        print(f"{cls}, {route}, documents: {n}")
        print(f"{cls}, {route}, valid replies: {sum(x['valid'] for x in here.values())} of {n}")
        print(f"{cls}, {route}, cut-off replies: {sum(x['cut_off'] for x in here.values())} of {n}")
        fields = list(next(iter(here.values()))["status"])
        for field in fields:
            right = sum(x["status"][field] == "right" for x in here.values())
            print(f"{cls}, {route}, {field}: right {right} of {n}")
