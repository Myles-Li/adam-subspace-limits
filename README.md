# When can a change of basis protect old outputs under Adam?

Imagine adding a new language to a tagger. Before training, you can change two adjacent matrices so their product stays exactly the same. The tagger starts with identical predictions. Will learning in the new coordinates preserve what it already knows?

For a **frozen representation and a linear readout**, the answer for all possible gradient histories can be computed from subspace angles. In the ideal sign limit, a direction with squared principal sine exactly one half needs three coordinates. Move just above that threshold and two suffice. With a positive Adam stabilizer the test changes. A second result gives the least possible worst relative interference for a required first-step gain.

[Paper](paper.pdf) · [Typst source](paper.typ) · [Lean proof](Certificate.lean) · [Experiment protocol](Protocol.md) · [Prior work and scope](Prior.md)

Learning can change under reparameterization, and [SIB](https://openreview.net/attachment?id=p6MoyF2fiq&name=pdf) already uses this fact for retention. Our question concerns the **existence and limits of one fixed map**. The paper derives an exact dimension budget, its long-history extension, and a gain-constrained tradeoff. This is a research note, version 1.0. It has not received external peer review.

The experiment uses a separate whitening heuristic. On English-to-German tagging a full-network disadvantage of 7.32 percentage points shrank to 0.12 after an exploratory expansion of the layerwise rate grid. The one-gradient predictor caught only three of nine harmful cases under the original rule. A head-only gain is weak evidence for full-model transfer.

## Start with an offline check

Use Python 3.11 or newer and NumPy (tested with 2.3.2). Run in a fresh, unpacked directory. Leave assertions enabled. No network, model, compiler or language data is needed for this check.

```sh
python -B verify.py
python -B tables.py
```

The first command checks the SHA-256 manifest, runs the numerical tests and reconstructs summaries from both sets of measurements. The second independently reconstructs every entry of the two accuracy tables and the prediction counts. The underlying measurements are in [scores.json.gz](scores.json.gz) and [wide.json.gz](wide.json.gz). [report.py](report.py) and [expanded.py](expanded.py) print arm-level retention, failures and runtimes. [sensitivity.py](sensitivity.py) gives feasibility counts and additional comparisons. Exact times and choices under a wall-clock cutoff can vary.

For only the mathematical examples run `python -B geometry.py`, `python -B cumulative.py` and `python -B check.py`. [geometry.py](geometry.py) takes orthonormal columns. Its `width` input is the **squared** sine as an exact rational. The numerical rotation helper deliberately rejects ambiguous boundaries. [cumulative.py](cumulative.py) supports exact rational comparisons, including angular tolerances with rational intermediate square roots. These small helpers do not certify floating-point training. In particular, taking a sign at an intended zero can turn roundoff into a full step. The test script reports an example.

## Lean 4

Install the toolchain in [lean-toolchain](lean-toolchain) with elan. Dependencies are pinned by [lake-manifest.json](lake-manifest.json). A first build needs the external mathlib packages and substantial disk space. Use the following from the repository root, with the first command optional if dependencies are already built.

```sh
lake exe cache get
lake build
lake env leanchecker -v Certificate
lake env leanchecker -v Gain
lake env leanchecker -v Radii
lake env leanchecker -v Limits
```

The local run used Lean 4.36.0, mathlib revision fc4f59e577feb1a4956671bc04ac18aaaf8cd842, and a private copy of cached dependencies. All four targets built. Each project module was replayed against its imports. This does not recheck mathlib from first principles. The compiler suggests the newer module layout on import. The exported checks use only propext, Classical.choice and Quot.sound, or subsets thereof. There are no project axioms or proof placeholders.

| Paper | Checked declarations in namespace Teach | Scope |
|---|---|---|
| Lemma 1 and Theorem 2 | [Certificate.lean](Certificate.lean), crossings, block_test, budget, build, ungrouped, raw_lower, principal_criterion | Real finite families, arbitrary rows and zero rows, signed proportional classes, strict width, compression, explicit witnesses and all weighted histories. The input s to the Lean criterion is a vector of **squared** sines. The old vectors P are projections of the principal family. |
| Lemma 1 and Corollary 3 | [Radii.lean](Radii.lean), radii, small | Finite distinct-scale cancellation by direct elimination, and the small-gradient implication. The finite theorem uses radii divided by the stabilizer. |
| Theorem 4 | [Limits.lean](Limits.lean), dwell, triangular, auxiliary_injective | Constant-run limits with variable bounded incoming state, Cesàro control given a vanishing envelope, and injectivity of a small residual projection's complement. |
| Theorem 5 and examples | [Gain.lean](Gain.lean), variance, turn, plane, gain, frontier, twoLayer, coupled, carry, indistinguishable | Spectral scalar optimization, achievable plane bounds, first-step gain inequality, and counterexample algebra. |

The general principal vector decomposition, orthogonal extension to unused old dimensions, general signed-class construction for positive stabilizer, angle transformations, convex hull argument, and full matrix optimizer realization remain paper proofs. The Lean result is a criterion in principal coordinates. It does not certify data, neural networks, source-to-binary translation, or numerical accuracy.

## Rebuild the paper

Run `typst compile paper.typ rebuilt.pdf` with Typst 0.15.1 and its default Libertinus fonts, or use the Python typst 0.15.2 binding. The paper intentionally has no author field. Differences between renderers may change the PDF hash.

## Rerun the study

Install PyTorch, NumPy and scikit-learn in an isolated environment. The CPU runs used torch 2.8.0+cpu, numpy 2.3.2 and scikit-learn 1.7.2. The language runs used torch 2.6.0+cu118, numpy 2.3.3 and an RTX 4060 Laptop. Use one BLAS thread. CPU is supported for language experiments but may be slow and yield different choices. Set device explicitly and avoid overlapping workloads when timing.

```sh
python -B bench.py shift --out digits
python -B bench.py turn --out digits
python -B verify.py digits
python -B stress.py shift cpu . more
python -B stress.py turn cpu . more
python -B verify.py more --wide
```

For one quick seed add `--seed 41` to a bench command. For the language runs put the unmodified [English EWT](https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/r2.16/en_ewt-ud-train.conllu) and [German GSD](https://raw.githubusercontent.com/UniversalDependencies/UD_German-GSD/r2.16/de_gsd-ud-train.conllu) r2.16 training files in a separate data directory as `en_ewt.conllu` and `de_gsd.conllu`. The program checks both SHA-256 values.

```sh
python -B bench.py pos --device cuda --folder data --out language
python -B verify.py language
python -B stress.py pos cuda data more_language
python -B verify.py more_language --wide
```

Use separate empty result directories for separate runs. Verification checks all supplied cells against archived validation measurements and non-time-based selections. It is strict about selected rates and uses a tolerance of 0.00005 for scores. Device or library changes can affect near ties. A full primary run covers 78 cells and 8,151 nonzero rate trials. The exploratory expansion covers 26 cells and 6,968 trials including overlaps. The secondary menu adds independent rates as low as 0.00005 and as high as 0.08 for A and B. The upstream rate in that product is capped at 0.0125. It repeats the primary menu first. These two sets of runs overlap and use the same evaluation splits.

Each record identifies task, seed, scope and dropout. Rate tuples are ordered B, A, upstream, truncated to the trainable groups. Each five-number validation or test vector gives new accuracy, new CE, old accuracy, old CE and disagreement with the old predictions. Accuracies and disagreement are fractions. CE uses natural logs. The test map stores the unchanged model and selected candidates only. Timers include probes, setup, training and validation. Replay uses equal new supervision plus one old batch of the same size per step. The comparison is an empirical diagnostic. The simple projection and SIB arms adapt their principles to the adjacent matrices and are not full reproductions of other systems.

## Credit and reuse

For reuse, cite *When can a change of basis protect old outputs under Adam?*, v1.0, the version or source URL you used and your changes. Retain the notices and prior-work links. This project used OpenAI Codex for research, programming, proofs, experiments and writing.

* Original Python and Lean sources, build configuration and code snippets are offered under the [MIT license](LICENSE). The dependency manifest is build metadata referring to external projects.
* Original paper text, source, tables, Markdown and any original compilation rights in the aggregate measurements are offered under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Plain facts and hashes carry no additional restriction from us.
* Third-party data and packages retain their own terms. No corpus text, image samples, features, model weights or third-party source trees are included. See Universal Dependencies [English EWT](https://universaldependencies.org/treebanks/en_ewt/) and [German GSD](https://universaldependencies.org/treebanks/de_gsd/) (CC BY-SA 4.0, respective treebank contributors). The scikit-learn digits data come from E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI, CC BY 4.0. The image shifts and rotations are applied locally. The embedded Libertinus font subset in the PDF is subject to the [SIL Open Font License](https://github.com/alerque/libertinus/blob/master/OFL.txt). External works and hyperlinks are excluded from the project licenses.

The New Computer Modern Math Book font subset in the PDF retains the [GUST Font License](https://tug.org/fonts/licenses/GUST-FONT-LICENSE.txt), copyright 2019-2026 Antonis Tsolomitis. Font files are not supplied separately.
