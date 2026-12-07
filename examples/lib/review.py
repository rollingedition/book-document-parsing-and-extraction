"""Setup for the chapter 7 and chapter 8 examples: the routes scored on the dev documents, the paired intervals, the line
items, granite-docling's pages read back, the sum-rule and token checks, and the review queue's grid and figure. Each
example prints its own results; these functions only compute them and draw the figure."""
import json
import math
from collections import Counter
from datetime import datetime

from lib import cases, checks, layout, metrics, pdfs, receipts, recorded, stats
from lib.figures import ACCENT, INK, new_figure, save
from matplotlib.ticker import MaxNLocator


def dev_routes():
    """The dev receipts both recordings hold, scored on each route: (docs, vision, OCR, shared IDs, vision scores, OCR scores)."""
    docs = {d["id"]: d for d in cases.load_receipts("dev")}
    vision = recorded.replies("vlm-2b")
    ocr = recorded.replies("text-4b-constrained")
    shared = sorted(set(vision) & set(ocr))

    def scored(rows, d):
        """(valid, status by field) for one document's recorded reply, as metrics.score_fields gives them."""
        return metrics.score_fields(docs[d], rows[d]["reply"], cases.truth_fields(docs[d]))

    return docs, vision, ocr, shared, {d: scored(vision, d) for d in shared}, {d: scored(ocr, d) for d in shared}


def validity_interval(vis, txt, shared):
    """The mean and 95% interval of the paired validity difference, vision minus OCR route, over every shared receipt."""
    return stats.bootstrap_interval([int(vis[d][0]) - int(txt[d][0]) for d in shared])


def invalid_causes(docs, ocr, txt, shared):
    """The OCR route's invalid replies counted by the cause pydantic reports."""
    causes = Counter()
    for d in shared:
        if not txt[d][0]:
            row = ocr[d]
            causes[metrics.invalid_cause(row, metrics.schema_errors(docs[d], row))] += 1
    return causes


def field_intervals(vis, txt, both):
    """For each schema field, in the order the model declares them: the right counts on each route over the receipts valid
    on both, then the mean and 95% interval of the paired difference, one difference per receipt."""
    rows = []
    for f in receipts.Receipt.model_fields:
        right_v = [vis[d][1][f] == "right" for d in both]
        right_o = [txt[d][1][f] == "right" for d in both]
        diffs = [int(v) - int(o) for v, o in zip(right_v, right_o)]
        mean, low, high = stats.bootstrap_interval(diffs)
        rows.append((f, sum(right_v), sum(right_o), mean, low, high))
    return rows


def line_item_scores(docs, d, vision, ocr):
    """Each route's line items for receipt d, with the F1 against the truth's items: (route, items or None, F1 or None)."""
    truth = cases.truth_fields(docs[d])
    truth_items = [{"description": i["description"], "amount": i["amount"]} for i in truth["line_items"]]
    out = []
    for name, rows in (("vision", vision), ("OCR route", ocr)):
        got = metrics.reply_line_items(docs[d], rows[d])
        if got is None:
            out.append((name, None, None))
        else:
            out.append((name, got, metrics.line_item_f1(got, truth_items, truth["currency"])))
    return out


def logprob_replies():
    """The 45 replies that have token logprobs, the same documents' replies without them, and the dev documents by ID."""
    rows = recorded.replies("text-4b-constrained-lp")
    base = recorded.replies("text-4b-constrained")
    docs = {d["id"]: d for d in cases.load_receipts("dev") + cases.load_invoices("dev")}
    return rows, base, docs


def first_tokens(rows):
    """Receipt rcp-dev-0000's first token: the probability of the grammar's choice and of the model's top choice, before
    the mask, and the entry of the second token, which the grammar forces."""
    first = rows["rcp-dev-0000"]["logprobs"]
    return math.exp(first[0]["logprob"]), math.exp(first[0]["top_logprobs"][0]["logprob"]), first[1]


def receipt_signals(paired):
    """The receipt amounts from checks.calibration's pairs, flattened: the value-probability scores, the OCR scores, the wrong flags."""
    return [x for p in paired for x in p[0]], [x for p in paired for x in p[1]], [x for p in paired for x in p[2]]


def dev_truth():
    """The dev documents, the truth table of those whose amounts are readable, and the IDs left out of it."""
    docs = cases.load_receipts("dev") + cases.load_invoices("dev")
    readable, unreadable = checks.truth_table(docs)
    return docs, readable, unreadable


def flag_rates(readable, prefix):
    """For the correct documents of one kind: their rules, each one's flag, and the false-flag rate with its 95% interval."""
    rules = checks.false_flags(readable, prefix)
    flags = [checks.flagged(r) for r in rules]
    rate, low, high = stats.bootstrap_interval([int(f) for f in flags])
    return rules, flags, rate, low, high


def queue_setup():
    """The recorded replies with logprobs, and their dev fields and invalid replies as the review queue scores them."""
    rows = recorded.replies("text-4b-constrained-lp")
    docs = {d["id"]: d for d in cases.load_receipts("dev") + cases.load_invoices("dev")}
    fields, invalid = checks.queue_fields(rows, docs)
    return rows, fields, invalid


def calibration(rows, docs):
    """checks.calibration's scores for the replies, and the same fields counted by status."""
    return checks.calibration(rows, docs), checks.field_statuses(rows, docs)


def scalar_auc(c):
    """The area under the ROC curve for the value probability over every scalar field, from checks.calibration's output."""
    single = c["single"]
    return checks.auc([p for p, _ in single], [w for _, w in single])


def split_planted(planted):
    """The planted fields a sum rule reads, and the planted fields no rule reads, as two lists of names."""
    read = [n for n in planted["planted"] if n in checks.COVERED_NAMES]
    unread = [n for n in planted["planted"] if n not in checks.COVERED_NAMES]
    return read, unread


def draw_trade(curve, chosen, documents, caught, n_docs, n_wrong):
    """The review queue's trade-off figure: documents sent against wrong fields caught at each cut, with the chosen cut marked."""
    fig, ax = new_figure()
    ax.plot([d for d, _ in curve], [c for _, c in curve], marker="o", color=ACCENT, label="each cut on the grid")
    ax.plot([documents], [caught], marker="o", color=INK, linestyle="none", label=f"chosen cut, {chosen:.3f} nats")
    ax.set_xlabel(f"documents sent to a person, of {n_docs}")
    ax.set_ylabel(f"wrong fields caught, of {n_wrong}")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
    save(fig, "review-queue-trade")


def granite_pages():
    """granite-docling's recorded DocTags read to Markdown: the dev invoices by ID, the Markdown by page name, and each
    document's page name."""
    folder = recorded.RECORDED / "granite-doctags"
    pages = json.loads((folder / "pages.json").read_text(encoding="utf-8"))
    docs = {d["id"]: d for d in cases.load_invoices("dev")}
    text = {}  # page name to its Markdown, read offline from the recorded DocTags with no page image
    for row in pages:
        doctags = (folder / f"{row['page']}.doctags.txt").read_text(encoding="utf-8")
        text[row["page"]] = layout.doctags_markdown(doctags, row["page"])
    page_of = {p.split("-p")[0]: p for p in text}  # a page is named by its document and its page index
    assert len(page_of) == len(text)  # one recorded page per document, so the documents can be read page by page
    return docs, text, page_of


def invoice_tests(docs, text, page_of, one_page):
    """Chapter 4's unit tests on each one-page document's recorded page, and whether its invoice number and date appear."""
    results, found, missing, dated, undated = {}, 0, [], 0, []
    for d in one_page:
        truth = cases.truth_fields(docs[d])
        results[d] = layout.unit_tests(text[page_of[d]], truth)
        flat = " ".join(text[page_of[d]].split())  # the same flattening the presence test uses
        # The invoice number is one of the presence test's three names, shown on its own so a miss can be traced.
        if " ".join(truth["invoice_number"].split()) in flat:
            found += 1
        else:
            missing.append(d)
        # The invoice date, written back in the document's own layout format: a page that drops the whole metadata block
        # loses the date as well as the number.
        fmt = cases._LAYOUT_DATES[docs[d]["layout"]]
        if datetime.strptime(truth["invoice_date"], "%Y-%m-%d").strftime(fmt) in flat:
            dated += 1
        else:
            undated.append(d)
    return results, found, missing, dated, undated


def marker_counts(text, docs):
    """For each planted marker kind: the pages whose text layer holds it, and of those, the pages granite-docling keeps it on."""
    layer = {}  # the same pages' text layers, read with pypdf for comparison; scanned and photographed pages have none
    for page in text:
        d, index = page.split("-p")
        layer[page] = pdfs.extract_page("pypdf", docs[d]["pdf_path"], int(index))
    counts = []
    for marker in layout.MARKERS:
        holding = [p for p in text if marker in layer[p]]
        counts.append((len(holding), sum(marker in text[p] for p in holding)))
    return counts
