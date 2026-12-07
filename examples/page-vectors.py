"""What one page's vectors are: the page-image vectors of pplx-embed-v2-late-0.6b at pool factor 1, as recorded.
Each page is a stack of 128-number vectors, one per part of the page the model reads, stored as float16, and each
vector has a length of one."""
import lib  # first: lib fixes the threads and seeds before numpy loads
from lib import pages, retrieval
import numpy

images = pages.vectors("pplx-pages", "images")
queries = pages.vectors("pplx-text", "queries")
print("pages with image vectors:", len(images))
assert set(images) == set(pages.pages())  # every page in the sample has its vectors

widths = sorted({array.shape[1] for array in images.values()})
assert widths == [128]                    # one width for every page, so MaxSim's dot products line up
print("dimension:", widths[0])
print("stored as:", next(iter(images.values())).dtype)

counts = numpy.array([array.shape[0] for array in images.values()])
print("vectors per page, fewest:", counts.min())
print("vectors per page, median:", int(numpy.median(counts)))
print("vectors per page, most:", counts.max())
print("vectors in all pages:", counts.sum())
print("bytes in all pages at pool factor 1:", pages.storage_bytes(images))

# one page the prose follows: its vector count and its bytes
example = "CDER_New_Drugs_Program_2019_Update-p000"
print("example page:", example)
print("example page vectors:", images[example].shape[0])
print("bytes per vector:", images[example][0].nbytes)  # 128 float16 numbers, two bytes each
print("example page bytes:", images[example].nbytes)

# every vector has length 1, so a dot product between two vectors is their cosine
norms = retrieval.lengths(images)
assert numpy.abs(norms - 1).max() < 0.002         # float16 rounding keeps each norm within 0.002 of 1
print("vector length, least:", round(float(norms.min()), 4))
print("vector length, most:", round(float(norms.max()), 4))

query_counts = [array.shape[0] for array in queries.values()]
print("queries:", len(queries))
print("query vectors, fewest:", min(query_counts))
print("query vectors, most:", max(query_counts))

# the sample's pages and queries by set and by generator, the pages left out of the sample, and the page images shipped
for label, count in retrieval.sample_tallies():
    print(label, count)

# the query vectors: the same width, and each of length 1 within float16 rounding
query_norms = retrieval.lengths(queries)
assert numpy.abs(query_norms - 1).max() < 0.002
print("query vector length, least:", round(float(query_norms.min()), 4))
print("query vector length, most:", round(float(query_norms.max()), 4))
