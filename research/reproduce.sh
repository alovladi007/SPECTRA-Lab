#!/usr/bin/env bash
# Run from the repository root in an isolated checkout and a dedicated Python environment.
set -euo pipefail
root="${1:?Usage: bash research/reproduce.sh CACHE_DIRECTORY STAGE}"
stage="${2:?Provide a stage name. See research/README.md.}"
mkdir -p "$root"
export PYTHONPATH="$PWD:$PWD/services/analysis:$PWD/services/shared${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
case "$stage" in
  index)
    python -m research.alexandria "$root/pbe" --download
    ;;
  sky-guard)
    python -m research.sky_guard
    ;;
  symmetry)
    python -m research.blind "$root/symmetry" --index "$root/pbe/alexandria.sqlite"
    python -m research.symmetry_rank "$root/symmetry"
    python -m research.symmetry_release "$root/symmetry"
    ;;
  families)
    python -m research.family_catalog "$root/pbe/alexandria.sqlite"
    python -m research.family_study "$root/pbe/alexandria.sqlite" "$root/family-study"
    ;;
  family-sensitivity)
    python -m research.family_sensitivity "$root/pbe/alexandria.sqlite" |
      cmp - research/family_sensitivity.csv
    node --experimental-strip-types research/tests/test_family_sensitivity.mjs
    ;;
  overlay-study)
    node --experimental-strip-types research/overlay_study.mjs "$root/overlay" 4096
    node --experimental-strip-types research/overlay_study.mjs "$root/overlay" 4096 publish
    ;;
  coating-grid)
    python -m research.film_grid "$root/coating-grid" --subdivisions 8
    python -m research.film_grid "$root/coating-grid" --subdivisions 8 --publish
    python -m research.film_process "$root/coating-grid" --power 12
    python -m research.film_process "$root/coating-grid" --power 12 --publish
    python -m research.film_confirmation "$root/coating-repeats"
    python -m research.film_confirmation "$root/coating-repeats" --publish
    ;;
  daily-inspection)
    python -m research.secom_stability research/secom "$root/refits"
    python -m research.secom_release "$root/refits"
    python -m research.secom_feedback "$root/feedback"
    ;;
  catalog)
    python -m research.sources "$root"
    python -m research.audit "$root"
    python -m research.hulls "$root"
    python -m research.layers "$root"
    python -m research.yield_study "$root"
    python -m research.catalog "$root"
    python -m research.verify_pairs "$root"
    ;;
  ensemble)
    python -m research.composition "$root/pbe"
    python -m research.export_models "$root/pbe"
    python -m research.strata "$root/pbe"
    python -m research.blind "$root/blind" --index "$root/pbe/alexandria.sqlite" --fit
    python -m research.transfer "$root" "$root/blind"
    python -m research.reported_gaps "$root"
    python -m research.propose "$root"
    ;;
  candidates)
    python -m research.parents "$root"
    python -m research.relax "$root"
    python -m research.curvature "$root"
    python -m research.boundary "$root"
    ;;
  competition)
    python -m research.competition "$root" --collect
    python -m research.energy "$root"
    ;;
  diffraction)
    python -m research.diffraction "$root" --simulate
    python -m research.powder_testdata "$root"
    node --experimental-strip-types research/powder_bench.mjs "$root/profiles.ndjson.gz" "$root/powder_results.csv"
    ;;
  sky130)
    if [[ ! -d "$root/sky130/.git" ]]; then
        git clone --no-checkout https://github.com/google/skywater-pdk-sky130-raw-data.git "$root/sky130"
    fi
    git -C "$root/sky130" checkout --detach 1f7214f2f81a0629303947a07e1ec00a28ae8a33
    python -m research.sky130 "$root/sky130"
    python -m research.sweep_transfer benchmark
    node --experimental-strip-types research/tests/test_sky.mjs
    ;;
  sem)
    python -m research.sem "$root/sem"
    node --experimental-strip-types research/sem_audit.mjs
    ;;
  measured)
    python -m research.opxrd "$root"
    python -m research.opxrd_cells "$root" --collect
    node --experimental-strip-types research/opxrd_bench.mjs "$root"
    ;;
  instructions)
    python -m app.ml.rlhf.atlas_pairs "$root/pbe/alexandria.sqlite" "$root/atlas-index"
    python -m research.atlas_qa "$root/pbe/alexandria.sqlite" "$root/atlas-index"
    ;;
    # The paired challenge uses its own versioned index.
  contrast)
    python -m app.ml.rlhf.contrast "$root/pbe/alexandria.sqlite" "$root/contrast-index"
    python -m research.compare_units "$root/pbe/alexandria.sqlite" "$root/contrast-index" --split test --release
    ;;
  title-router)
    python -m research.title_router
    ;;
  topics)
    python -m research.weights "$root/base-medium" 1.5B
    python -m research.topics "$root/base-medium" "$root/fitted-topics" --compact
    python -m research.topics "$root/base-medium" "$root/fitted-topics" --publish
    python -m research.topic_release
    ;;
  junction)
    if [[ ! -d "$root/iv/.git" ]]; then
        git clone --no-checkout https://github.com/blueberrye-io/diode-iv-measurements.git "$root/iv"
    fi
    git -C "$root/iv" checkout --detach eb3630f1bc57d71ea3b39652beac6ad36ab29a6e
    python -m research.junction "$root/iv"
    ;;
  dft)
    python -m research.electronic "$root/dft"
    python -m research.additional "$root/dft" --merge
    python -m research.reaction_dft "$root" "$root/dft" --publish
    python -m research.recheck "$root" "$root/dft" agm003186907 agm002225516 agm002188350 agm005259547 NaSiTe4Y GeNaSe4Y
    python -m research.recheck "$root" "$root/dft" --level tight agm003186907 agm005259547
    python -m research.compare "$root/dft"
    python -m research.refine "$root/internal" --steps 18
    python -m research.refine "$root/internal" --steps 46
    python -m research.refine "$root/internal" --steps 75 --export
    ;;
  evidence)
    python -m research.evidence
    python -m research.investigate --base "$root/base-medium" --bench research/routing.json
    ;;
  languages)
    python -m research.weights "$root/base-small" 0.5B
    python -m research.gap_lm "$root/pbe" "$root/base-small" "$root/fitted-small"
    python -m research.weights "$root/base-medium" 1.5B
    python -m research.cache_lm "$root/pbe" "$root/base-medium" "$root/fitted-medium"
    python -m research.publish_models "$root/fitted-small" "$root/fitted-medium"
    python -m research.screening_cohort "$root/pbe/alexandria.sqlite" --publish
    ;;
  screening)
    python -m research.screening_cohort "$root/pbe/alexandria.sqlite" --publish
    ;;
  devices)
    python -m research.foundry "$root/gf180"
    python -m research.gmin "$root/gf180"
    cp "$root/gf180/comparisons.csv.gz" research/gf180/
    cp "$root/gf180/LICENSE" research/gf180/
    ;;
  films)
    if [[ ! -d "$root/ri/.git" ]]; then
        git clone --filter=blob:none --no-checkout https://github.com/polyanskiy/refractiveindex.info-database.git "$root/ri"
    fi
    git -C "$root/ri" checkout --detach e6d15e364f70de1cad8a96a20f75689f2fba8b21
    python -m research.optics "$root/ri"
    ;;
  titles)
    python -m research.publications "$root/crossref"
    python -m research.latent
    ;;
  *)
    echo "Unknown stage $stage" >&2
    exit 2
    ;;
esac
