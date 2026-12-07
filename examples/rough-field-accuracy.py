"""Per-field accuracy of the rough pipeline on the 30 chapter 1 documents, receipts against invoices, drawn as a
figure. Each bar is the share of its class that is right on that field, and the bar carries the count, so 4/10 and
13/20 are read as the same kind of number. The point rests on the counts printed here, which the figure repeats."""
from lib import figures, metrics, receipts  # first: the threads and seeds are fixed by lib

results = metrics.chapter1_results()
groups = {"receipts": lambda doc: doc["id"].startswith("rcp-"),   # the two kinds of document, drawn side by side
          "invoices": lambda doc: doc["id"].startswith("inv-")}
fields = receipts.CHAPTER_1_FIELDS

# counts[group][field] = (right, documents) for that group
counts = {}
for group, keep in groups.items():
    rows = [right for doc, _, right, _ in results if keep(doc)]
    counts[group] = {field: (sum(r[field] for r in rows), len(rows)) for field in fields}
    for field in fields:
        right, total = counts[group][field]
        print(f"{field}, {group}: {right}/{total}")

fig, ax = figures.new_figure()
width = 0.38                                        # each group's bar, side by side within a field
for offset, (group, color) in enumerate(zip(groups, figures.SERIES)):
    xs = [i + (offset - 0.5) * width for i in range(len(fields))]
    rates = [counts[group][field][0] / counts[group][field][1] for field in fields]
    bars = ax.bar(xs, rates, width, color=color, label=f"{group} ({counts[group][fields[0]][1]})")
    for bar, field in zip(bars, fields):            # the count on each bar, so no reader needs the colour alone
        right, total = counts[group][field]
        ax.annotate(f"{right}/{total}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha="center", va="bottom", fontsize=8, color=figures.INK)
ax.set_xticks(range(len(fields)), fields)
ax.set_ylim(0, 1.12)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
ax.set_ylabel("documents right")
ax.grid(axis="y", color=figures.RULE)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right")
figures.save(fig, "rough-field-accuracy")
