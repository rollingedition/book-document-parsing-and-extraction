# tessdata_fast, as shipped with this book

- Source: `tesseract-ocr/tessdata_fast`.
- `eng.traineddata` and `ind.traineddata` come from commit `923915d4ced2a7235221788285785a29c4a42d4a`.
- `LICENSE` comes from commit `87416418657359cb625c412a48b6e1d6d41c29bd`, because the language files' commit has no LICENSE file.
- Licence: Apache-2.0.

| File | Bytes | SHA-256 |
| --- | --- | --- |
| eng.traineddata | 4,113,088 | 7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2 |
| ind.traineddata | 1,122,661 | 69786901da87ab8766c1ea7fbb10b28f2110c14da3f6c8f2735df131fba95d88 |

Shipped as data, not pinned in `examples/models.toml`, because `re-check models` pins Hugging Face repositories only (plan item 19).

## A note on the tesserocr wheel (not this folder)

The pinned `tesserocr` 2.13.0 wheel bundles shared libraries. Its `.so` needs `libleptonica`, which needs `libtiff`, which needs the bundled `libjbig` (JBIG-KIT, GPL version 2, per its upstream `COPYING`). The GPL's conditions apply to anyone who redistributes that wheel. This book installs it from PyPI and doesn't redistribute it, and no example reads a JBIG-compressed image. Traced by the chapter 5 technical review (T-6).
