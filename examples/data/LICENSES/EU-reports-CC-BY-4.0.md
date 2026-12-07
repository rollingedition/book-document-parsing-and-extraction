# European Commission reports: CC BY 4.0 notices (HR desk)

Two reports in `examples/data/research/pages.jsonl`. Each carries a reuse notice in its own parsed text. The publisher pages on op.europa.eu are in the field the metadata gives, but their static HTML (fetched on the build date) carries no licence text, so the publisher check is **not confirmed** (see `notes/data-build-research.md`).

## annual_report_on_intra-eu_labour_mobility-KE0125029ENN (202 pages)

- Publisher page (metadata): https://op.europa.eu/en/publication-detail/-/publication/18e1e399-e50c-11ef-bc1c-01aa75ed71a1/language-en
- Notice, parsed text page 3, quoted: "Except otherwise noted, the reuse of this document is authorised under a Creative Commons Attribution 4.0 International (CC-BY 4.0) licence … allowed provided appropriate credit is given and any changes are indicated."
- Same page, quoted: "For any use or reproduction of elements that are not owned by the European Union, permission may need to be sought directly from the respective rightsholders."

## future-oriented_occupations_in_the_eu-KE0125043ENN (51 pages)

- Publisher page (metadata): https://op.europa.eu/fr/publication-detail/-/publication/5ca1d094-08b0-11f0-b1a3-01aa75ed71a1/language-en
- Notice, parsed text page 2, quoted: "Except otherwise noted, the reuse of this document is authorised under a Creative Commons Attribution 4.0 International (CC-BY 4.0) licence … allowed provided appropriate credit is given and any changes are indicated." The URL after "licence" is garbled in the parsed text and is not used.
- Same page, quoted: "For any use or reproduction of elements that are not owned by the European Union, permission may need to be sought directly from the respective rightholders."

## Pages whose figures are credited to others

The Commission's notice does not cover elements owned by others. Pages whose figures are credited to another organisation or dataset (a "Source:" line naming one, or a bare "Source:" label that cannot be read) have their images withheld; the text still ships. The list is in `pages.jsonl` (`image_excluded`) and in `notes/data-build-research.md`.
