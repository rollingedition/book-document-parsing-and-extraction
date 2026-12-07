"""The router and the best single route on the 100 held-out documents, paired as route-scoreboard pairs them, and the review
queue on the 40 receipts with logprobs, at the cut chosen on dev. The rule and the cut are read from dev, and nothing here
is tuned on held-out; a dev route with no held-out recording for its class stops the run."""
from lib import SEED, choose, routes, stats  # first: lib fixes the threads and seeds before any numerical library loads

docs, dev = choose.dev_scores()
choice = routes.best_by_class(dev, docs)  # the router's rule, chosen on dev
for cls in routes.CLASSES:
    print(f"dev route, {cls}: {choice[cls]}")

held = routes.held_docs()
print("held-out documents:", len(held))
for cls in routes.CLASSES:
    print(f"held-out documents, {cls}: {sum(routes.doc_class(d) == cls for d in held)}")

router_route, router = choose.held_router(choice, held)
name = routes.recording_for(router_route["receipt"], "receipt", "held")
has_logprobs = all(row.get("logprobs") is not None for row in routes.replies(name).values())  # the router's receipt route
print(f"router receipt route, logprobs on held-out: {'yes' if has_logprobs else 'no'}")

single = routes.scores("chapter-1-4b", held, "held")
print("single route, documents covered:", len(single))
print("single route, valid replies:", sum(x["valid"] for x in single.values()))
print("single route, document accuracy:", f"{routes.mean_accuracy(single):.3f}")
print("router, documents covered:", len(router))
print("router, valid replies:", sum(x["valid"] for x in router.values()))
print("router, document accuracy:", f"{routes.mean_accuracy(router):.3f}")
ids = sorted(single)  # the same documents for both: every held-out document, which both cover
mean, low, high = stats.bootstrap_interval([router[d]["accuracy"] - single[d]["accuracy"] for d in ids])
print(f"router minus single route, document accuracy difference: {mean:.3f}")
print(f"router minus single route, 95% interval low: {low:.3f}")
print(f"router minus single route, 95% interval high: {high:.3f}")
choose.validity("router minus single route", router, single, ids)
choose.both_valid("router minus single route", router, single, ids)
print(f"bootstrap seed: {SEED}")
choose.print_queue(docs, held, single, has_logprobs)
