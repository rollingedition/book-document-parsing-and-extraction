"""Every route on the 100 dev documents, each paired against the best single route on the documents both cover. Validity
comes first, then document accuracy, then the fields of the documents valid both ways, as chapter 2 counts them. The
per-class lines pair each route with the best single route within one class; a difference is established only where its
95% interval excludes zero, and the interval is printed beside it so the reader can check."""
from lib import SEED, choose, routes  # first: lib fixes the threads and seeds

docs, scored = choose.dev_scores()
covering, best = choose.best_single(docs, scored)
print("dev documents:", len(docs))
print("routes covering every dev document:", ", ".join(covering))
print("best single route:", best)
print(f"seed: {SEED}")  # the bootstrap's seed, printed so the intervals can be reproduced

for route in routes.ROUTES:
    choose.route_lines(route, scored[route])
    if route == best:
        continue  # the reference has no difference from itself
    label = f"{route} minus {best}"
    shared = sorted(scored[route])  # every document this route covers, which the best single route covers too
    choose.validity(label, scored[route], scored[best], shared)
    choose.accuracy(label, scored[route], scored[best], shared)
    choose.both_valid(label, scored[route], scored[best], shared)

choose.class_lines(docs, scored, best)
