"""Produce bounded evidence units from numerical releases for a local assistant.

Each text is a deterministic rendering. Language models can rank evidence
IDs but can never provide the numerical answer, URI or application action.
"""

import json
from research.alexandria import digest
from research.sources import ATLAS


def build():
    cards = []

    def data(key):
        return json.loads((ATLAS / (key + ".json")).read_bytes())

    def add(key, area, title, terms, answer, limit, next_step, *sources):
        cards.append(
            dict(
                id=key,
                area=area,
                title=title,
                terms=terms,
                answer=answer,
                limit=limit,
                next=next_step,
                sources={k: digest(ATLAS / (k + ".json")) for k in sources},
            )
        )

    p = data("population")
    add(
        "coverage",
        "Crystal screen",
        "Which PBE materials were indexed?",
        "Alexandria crystals database entries records volume compounds structures composition search screening scale",
        f'{p["rows"]:,} calculated structures represent {p["composition_count"]:,} reduced compositions. The offline edition includes {p["portable"]:,} gapped entries with zero reported hull.',
        "Individual calculations can describe different forms of the same composition.",
        "Use exact element and space group filters against the full database.",
        "population",
    )
    a = data("audit")["screen"][1]
    add(
        "release",
        "Hull audit",
        "How much did the release change the shortlist?",
        "JARVIS version switch changed dropped added energy above hull 50 meV threshold pass fail",
        f'{a["dropped"]+a["added"]:,} of {a["paired"]:,} matched cases changed sides of the 50 meV/atom cutoff. {a["dropped"]:,} dropped out and {a["added"]:,} entered.',
        "This comparison fixes the gap window at 0.5–3 eV. A label change can reflect a different reference set.",
        "Compare the neighboring cutoffs and the phase reconstruction before choosing a label.",
        "audit",
    )
    h = data("hulls")["normalization"]
    add(
        "normalization",
        "Hull audit",
        "Is the energy convention consistent across polymorphs?",
        "JARVIS Eform formation atoms units per formula normalization phase residual diagnostic",
        f'For {h["current"]["groups"]:,} formula groups the median spread of formation energy minus reported hull changed from {h["prior"]["median_residual_meV"][0]:.3f} to {h["current"]["median_residual_meV"][0]:.3f} meV/atom. A formula-size rescaling diagnostic reduces the newer spread to {h["current"]["median_residual_meV"][1]:.3f} meV.',
        "This is a clue about conventions. It does not identify the generating code or justify a blanket correction.",
        "Compare the source fields, elemental balances and per-atom objectives.",
        "hulls",
    )
    links = data("links")
    g = data("geometry")
    valid = [
        r
        for r in links
        if g[r["id"]]["geometry"] == "close"
        and min(r["gap"], r["opt"], r["mbj"]) >= 0.5
        and max(r["gap"], r["opt"], r["mbj"]) <= 3
        and max(r["hull"], r["reconstructed"]) <= 0.05
        and 0 <= r["direct"] - r["gap"] <= 0.0500000001
    ]
    best = min(
        valid, key=lambda r: max(r["gap"], r["opt"], r["mbj"]) - min(r["gap"], r["opt"], r["mbj"])
    )
    add(
        "matched",
        "Crystal screen",
        "Where do three band gap calculations agree?",
        "Alexandria JARVIS matched overlap geometry optB88 mBJ comparison cross source Sn2GeTe3 closest",
        f'The default screen retains {len(valid):,} close pairs. {best["formula"]} ({best["id"]}, {best["jid"]}) has gaps of {best["gap"]:.4f}, {best["opt"]:.4f} and {best["mbj"]:.4f} eV in PBE, optB88-vdW and mBJ.',
        "Agreement between approximations does not provide a measured optical gap.",
        "Inspect the geometry tolerance and competing phases of this pair.",
        "links",
        "geometry",
    )
    c = data("crystal")
    test = data("transfer")["cohorts"]["test"]
    s = data("strata")["controls"]
    add(
        "ensemble",
        "Models",
        "Does composition screening enrich the best ranked tenth?",
        "precision enrichment model joint gap stability composition neural network train test unseen chemical systems DeepSets",
        f'{s["hits"]:,} of {s["top_decile_rows"]:,} top-ranked held-out calculations met both criteria ({s["hits"]/s["top_decile_rows"]:.2%}), versus {c["metrics"]["joint"]["prevalence"]:.2%} overall. Test systems numbered {s["test_systems"]:,}.',
        "These are computational labels from one database. The ranking does not predict experimental yield.",
        f'For {test["uniform"]["n"]} experimental gap records in unseen systems, gap average precision was {test["uniform"]["ap"]:.1%} with equal symmetry weights and {test["empirical"]["ap"]:.1%} with training frequencies. See the transfer test in Models.',
        "transfer",
        "crystal",
        "strata",
    )
    models = data("gap")
    add(
        "language",
        "Models",
        "Did language adapters beat the character baseline?",
        "Qwen LM LLM transformer LoRA test results average precision TF-IDF gap classifier",
        "Average precision for adapter versus character model was "
        + ", ".join(
            f'{m["lora"]["ap"]:.3f} versus {m["ngram"]["ap"]:.3f} ({m["base"].split("-")[1]})'
            for m in models
        )
        + ".",
        "Both approaches use formula and space group. The models saw different numbers of training rows.",
        "Read the paired intervals and compare each model to its own matched control.",
        "gap",
    )
    prop = data("proposals")
    runs = data("relax")
    add(
        "proposals",
        "Hypotheses",
        "How were missing compositions prioritized?",
        "novel missing unknown discovery substitution proposals shortlist new compounds absence relaxation two start CHGNet",
        f'{prop["missing_compositions"]:,} distinct compositions were absent from both snapshots. Of {len(runs)} tested, {sum(r["consistent"] for r in runs)} passed the two-start relaxation checks.',
        "No exhaustive literature, patent or phase search was performed. Absence does not imply novelty.",
        "Inspect the substituted sites and compare the two starting geometries.",
        "proposals",
        "relax",
    )
    mesh = data("boundary")
    clean = [
        n for n, r in mesh.items() if all(v["lowest_THz"] > 0 for step in r for v in step["grid"])
    ]
    add(
        "phonon",
        "Hypotheses",
        "Which proposed crystals passed the sampled vibration test?",
        "NaSiTe4Y NaYSiTe4 phonon imaginary mode frequency vibration lattice dynamics soft stability wave vectors",
        f'Positive nontranslational frequencies at all eight sampled points for both displacements were found for {", ".join(clean) or "none of the candidates"}.',
        "A coarse CHGNet mesh misses intermediate wave vectors and does not establish dynamical stability.",
        "Read the signed minima and check residual forces before planning a denser calculation.",
        "boundary",
    )
    d = data("electronic")
    add(
        "electrons",
        "Hypotheses",
        "What band gaps did the independent calculations give?",
        "GPAW DFT PAW PBE electronic structure residual forces k mesh NaYGeSe4 NaYSiTe4 GeNaSe4Y NaSiTe4Y direct",
        " ".join(
            f'{k} on {"×".join(map(str,v["params"]["mesh"]))} gave {v["gap_eV"]:.3f} eV with peak residual force {v["max_force"]:.3f} eV/Å.'
            for k in d
            if not k.startswith("agm")
            for v in d[k].values()
        ),
        "Frozen geometry, localized basis and no spin–orbit correction. These numbers do not prove a stable phase or an experimental gap.",
        "Check the corresponding parent calculation and the sensitivity to relaxation.",
        "electronic",
    )
    o = data("optics")
    f = o["designs"][0]
    add(
        "optical",
        "Film design",
        "Which coating reduced modeled silicon reflection?",
        "SiO2 TiO2 film optics antireflection stack thickness tolerance broadband wavelength incidence",
        f'{f["films"][0]} at {f["nm"][0]} nm above {f["films"][1]} at {f["nm"][1]} nm reduced the modeled normal-incidence band mean from {o["bare"]:.2%} to {f["normal"]:.2%}. Worst sampled mean across angles and thickness offsets was {f["dense"]:.2%}.',
        "Unweighted 400–1,000 nm mean. The optical constants may differ in a deposited film.",
        "Change the thickness tolerance and angle, then export the spectrum.",
        "optics",
    )
    add(
        "layers",
        "2D interfaces",
        "How do I find a strained two-dimensional interface?",
        "heterostructure lattice matching strain twist rotation supercell monolayer van der Waals stacking POSCAR",
        f'The builder searches over integer in-plane supercells for pairs from {len(data("layers")):,} filtered JARVIS entries. It reports the strain and rotation for each match.',
        "A geometric fit cannot establish a band offset, an equilibrium spacing or adhesion.",
        "Constrain the supercell size and misfit, then export the stack for relaxation.",
        "layers",
    )
    y = data("secom")
    add(
        "yield",
        "Yield review",
        "How was fab failure detection evaluated?",
        "SECOM process sensor manufacturing failures chronological day budget inspection precision recall yield leakage missing",
        f'The historical set has {y["fail"]} failures among {y["rows"]:,} examples and {y["observed"]:,} observed sensor cells. {len(y["folds"])} test windows follow their training periods.',
        "The same historical source underlies all windows. Sensor identifiers cannot identify root causes.",
        "Compare missed failures and false alerts at the same review budget.",
        "secom",
    )
    g = data("devices")
    q = g["summary"]
    add(
        "gmin",
        "Transistors",
        "Are low-current predictions sensitive to GMIN?",
        "SPICE ngspice GF180 leakage bias drain simulator conductance model PDK subthreshold numerical sensitivity pA",
        f'A 10⁻¹² to 10⁻¹⁵ S change shifted {q["exceeds_reference"]:,} of {q["low"]:,} nonzero reference points below 100 pA by more than the reference magnitude. {g["sensitivity"]["above_microamp"]["exceeds"]:,} of {q["on"]:,} points at or above 1 µA met that criterion.',
        "These are regression sweeps. The reference is a model output and includes rounding.",
        "Compare the signed drain and bulk biases with the conductance term before interpreting leakage.",
        "devices",
    )
    j = data("junction")["traces"]
    add(
        "diode",
        "Diodes",
        "What series resistance is fitted to each measured diode?",
        "1N4004 SB560 Schottky rectifier current voltage extraction SMU forward ideality resistance Shockley SPICE card",
        "At 10 µA–40 mA the fitted values were "
        + ", ".join(
            f'{r["reference"]["series"]:.3f} Ω for {k.split("_")[0].upper()}'
            for k, r in j.items()
            if "reference" in r
        )
        + ".",
        "An apparent series term can absorb other measurement or model errors.",
        "Compare the four withheld blocks and the no-resistance model before exporting.",
        "junction",
    )
    add(
        "floor",
        "Diodes",
        "Can the reverse-bias sweep resolve nanoampere leakage?",
        "instrument floor reverse range autorange 1N4004 meter noise SMU precision nanoamp",
        "At −10 V the measured currents with automatic and fixed range are "
        + " and ".join(
            f'{next(v[2] for v in j[k]["points"] if v[0]==-10)*1e9:.2f} nA'
            for k in ["1n4004_reverse", "1n4004_reverse_10uA_range"]
        )
        + ".",
        "The sign disagrees. The source cautions against quantitative use below about 50 nA.",
        "Compare the two original terminal sweeps and establish an independent floor.",
        "junction",
    )
    add(
        "papers",
        "Literature",
        "Which literature can I search?",
        "Crossref retrieve publication article title DOI latent papers lithography packaging metrology memory citations",
        f'The offline search covers {len(data("publications")["records"]):,} DOI-linked titles in {len(data("publications")["sections"])} research areas.',
        "Title similarity and citation counts do not verify a result. Abstracts and article texts are outside this corpus.",
        "Use intersecting terms, save papers and verify methods at the publisher.",
        "latent",
        "publications",
    )
    return cards


if __name__ == "__main__":
    cards = build()
    (ATLAS / "evidence.json").write_text(
        json.dumps(cards, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print(len(cards), cards[3]["answer"])
