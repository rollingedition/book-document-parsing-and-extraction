"""Dev document accuracy against median seconds per page, one point per route and class, from the timing recording without
its after-load rows. The router's route for each class is drawn in the accent; the other routes are ink, dashed and hollow.
The seconds count model calls only (seconds-per-page prints the full cost)."""
from lib import choose, routes  # first: lib fixes the threads and seeds before any numerical library loads

from lib.figures import ACCENT, INK, new_figure, save  # the book's figure style, shared by every figure

docs, scored = choose.dev_scores()
choice = routes.best_by_class(scored, docs)
fig, ax = new_figure()
for route, (_, classes) in routes.ROUTES.items():
    for cls in classes:
        c = choose.cost(route, cls, docs)
        accuracy = choose.class_accuracy(route, cls, docs, scored)
        print(f"{route}, {cls}, documents timed: {c['n']}")
        print(f"{route}, {cls}, median seconds per page: {choose.fixed(c['seconds'])}")
        print(f"{route}, {cls}, document accuracy: {accuracy:.3f}")
        x, y = float(c["seconds"]), accuracy  # plotting only: the printed values are exact
        if choice[cls] == route:
            ax.scatter([x], [y], color=ACCENT, s=36)
        else:
            ax.scatter([x], [y], facecolors="none", edgecolors=INK, linestyles="--", s=36)
        ax.annotate(f"{route}, {cls}", (x, y), color=INK, xytext=(6, 4), textcoords="offset points")
ax.set_xlabel("median seconds per page")
ax.set_ylabel("document accuracy on dev")
save(fig, "route-accuracy-by-seconds")
