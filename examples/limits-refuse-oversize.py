"""Docling's own limits, set explicitly: an over-limit file is refused before parsing, a file past the timeout comes back
PARTIAL_SUCCESS, and a huge declared page passes with no limit hit."""
from lib import gate  # first: lib fixes the threads and seeds before Docling loads

import tempfile

from docling.exceptions import ConversionError
from pypdf import PdfReader

files = gate.planted_files(tempfile.mkdtemp())  # case ID: planted file; the paths are not printed
limits = dict(max_num_pages=gate.MAX_NUM_PAGES, max_file_size=gate.MAX_FILE_SIZE)
limited = gate.converter(gate.GENEROUS_TIMEOUT_SECONDS)  # the cases that must finish
short = gate.converter(gate.TIMEOUT_SECONDS)

print("max_num_pages:", gate.MAX_NUM_PAGES)
print("max_file_size:", gate.MAX_FILE_SIZE, "bytes")
print("document_timeout:", gate.TIMEOUT_SECONDS, "s")  # the only seconds printed: the setting itself
for case, path in files.items():
    # each label before its colon is unique, so the prose can bind a value to it
    print(f"pages in file, {case}: {len(PdfReader(path).pages)}")  # counted from the file, not the generator
    try:
        result = (short if case == "timeout" else limited).convert(path, **limits)
    except ConversionError as error:  # refused before parsing
        message = str(error)
        limits_hit = [name for name in ("max_num_pages", "max_file_size") if name in message]
        assert len(limits_hit) == 1, f"refused for a reason other than a limit: {message}"  # any other error fails here
        limit = limits_hit[0]
        print(f"outcome, {case}: refused with {type(error).__name__}, by {limit}")
        continue
    print(f"status, {case}: {result.status.name}")
    print(f"pages in document, {case}: {len(result.document.pages)}")
    if case == "timeout":  # the timeout is recorded as an error, and the result is returned
        assert any("timeout" in e.error_message for e in result.errors), "no timeout error was recorded"
    if case == "declared-large-page":
        assert result.status.name == "SUCCESS" and not result.errors, "a limit was hit on the declared page"
        print(f"declared page size, {case}: 3000 x 3000 pt")
        print(f"elements, {case}: {len(list(result.document.iterate_items()))}")
