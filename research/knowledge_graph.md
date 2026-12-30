# Trace an evidence connection

Open **Research studio → Knowledge graph**. The graph is built from the same portable data as the other Studio work areas. It does not need a graph server or any external API. Only following a reference link contacts the target publisher.

1. Start with GaN and choose **Pin as start**. Filter its linked records to patents.
2. Open US5880486A, follow the light-emitting diode tag, then export the path. Direction arrows retain the original statement even when the path traverses the statement backwards.
3. Find the Photonics topic. The default path omits title mentions and Crossref topic membership. Enabling these relationships can join very different papers.
4. Search for `JVASP-1174`. Select **Inspect cell** to measure the GaAs structure or **Compare GaAs** to inspect other calculations. Save any exports before switching tabs.
5. Choose **Material** and search for `NaI`, `INa` or `I2Na2`. Each finds the same composition. The graph prioritizes element capitalization, so `CoS` and `COS` have different first matches. Integer ratios and one level of grouped terms are supported. For example, `Na2Zn(GeS3)2` and `Na2ZnGe2S6` both find the parent of a proposed substitution.

The portable comparison table covers 54 compositions. With the full Alexandria index connected, **Compare** sends any graph composition or calculation to Materials search. Grouped labels expand to plain integer formulas for this handoff. A composition drawn from diffraction or publication data may have no matching calculated record. Graph membership and edge counts stay fixed across deployment modes.

## What a link means

The graph contains 39,501 nodes and 47,783 distinct directed statements. There are 5,079 composition nodes, 13,071 calculations, 909 measurement records, 27 device headings and families, seven process headings, 20,206 publication records, 14 patent publications, 166 studies and 22 topics.

- Source-qualified calculation IDs prevent accidental cross-database joins. Materials use normalized whole-number composition keys. Published structures at a common stoichiometry can have different space groups and physical properties.
- A crosswalk links the unique Alexandria–JARVIS matches from **Crystal screen**. Each calculation has one composition edge, including records shared by the crosswalk, materials sample and hypotheses. For the 150 proposals, the graph reduces the 73 distinct archived parent formulas and independently checks the result by reversing the proposed species replacement. A candidate remains a virtual study.
- Experimental diffraction relationships use the phase labels supplied by opXRD. Electrical sweeps retain family paths and trace hashes. SEM links refer to individual image digests.
- Publication identifiers are case-normalized DOIs. The graph combines Crossref metadata with examples from the Dong et al. text-mined band-gap corpus. A mined value requires verification in its primary source. Exact formula tokens are case sensitive and restricted to the selected formula list. Device and process expressions record the matched words. Title matching may include unrelated uses of the same word.
- Patent subjects are hand-assigned descriptions of selected US publications. Each record links to its source document. These tags describe subjects, without claiming a legal conclusion, claim interpretation or a verified connection to any specific experimental device. Original tags, document numbers and source links are in [the graph model](../apps/web/src/app/dashboard/research/evidenceNetwork.ts). For example, inspect [US5880486A](https://patents.google.com/patent/US5880486A/en) or [US20140151634A1](https://patents.google.com/patent/US20140151634A1/en).

The path search uses breadth-first traversal with unit edge cost. It returns the first shortest path in input order, with both endpoints and the source basis for each step. It assigns no causal weight or reliability score. Repeating a title token gives a single connection. Formula aliases and normalized search terms never extend the title-mining vocabulary.

## Provenance and verification

Open **Calculation provenance** or export a path or its connections. Each calculation includes a `provenance` object with source, native record ID and release and archive SHA-256 digests. Alexandria has a release manifest, an archive filename, a zero-based shard and a zero-based row within that shard. Single-archive sources have a null shard. A JARVIS record present only in the crosswalk has a null ordinal because that table locates the Alexandria row only. Cell digests are included where available. Neighbor exports include all matches of the chosen type across pages.

Run `node research/tests/test_graph.mjs` for endpoint, direction, formula, provenance and path checks. The test pins the SHA-256 of the 73 parent ID, reduced composition, shard and ordinal tuples ordered by ID. Run `node research/tests/test_graph.mjs data-local/pbe/alexandria.sqlite` with Node 22.18 or later to verify each tuple directly by a read-only primary-key lookup. Use `python -m research.tests.test_graph_browser /path/to/chromium SPECTRA-Studio.html` to exercise offline browser exports and cross-area navigation.
