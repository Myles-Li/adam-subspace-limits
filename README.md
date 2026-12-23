# When can a change of basis protect old outputs under Adam?

Imagine adding a new language to a tagger. Before training, you can change two adjacent matrices so their product stays exactly the same. The tagger starts with identical predictions. Will learning in the new coordinates preserve what it already knows?

For a **frozen representation and a linear readout**, the answer for all possible gradient histories can be computed from subspace angles. In the ideal sign limit, a direction with squared principal sine exactly one half needs three coordinates. Move just above that threshold and two suffice. With a positive Adam stabilizer the test changes. A second result gives the least possible worst relative interference for a required first-step gain.

[Paper](paper.pdf) · [LaTeX source](paper.tex) · [Build instructions](BUILD.md) · [Lean proof](Certificate.lean) · [Experiment protocol](Protocol.md) · [Prior work and scope](Prior.md)

Learning can change under reparameterization, and [SIB](https://openreview.net/attachment?id=p6MoyF2fiq&name=pdf) already uses this fact for retention. Our question concerns the **existence and limits of one fixed map**. The paper derives an exact dimension budget, its long-history extension, and a gain-constrained tradeoff. This is a research note, version 1.1.1. It has not received external peer review.

The experiment uses a separate whitening heuristic. On English-to-German tagging a full-network disadvantage of 7.32 percentage points shrank to 0.12 after an exploratory expansion of the layerwise rate grid. The one-gradient predictor caught only three of nine harmful cases under the original rule. A head-only gain is weak evidence for full-model transfer.

## Can eight trials replace 105?

The study introduced in [v1.1.0](https://github.com/Myles-Li/adam-subspace-limits/releases/tag/v1.1.0) tests two shortlists for full-network Adam fine-tuning with PCA scaling. Both lists were fixed before training on three new transfers. A validation split on each new task still selects the final setting. The numbers are mean new-task test accuracies over five separately pretrained data blocks per transfer.

| Transfer | Fixed eight | Eight learned from earlier validation results | All 105 |
|---|---:|---:|---:|
| Italian to Portuguese tagging | 59.32% | 58.69% | 59.10% |
| Dutch to Polish tagging | 42.99% | 42.99% | 42.99% |
| MNIST to USPS digits | 39.36% | 42.08% | 42.08% |

The fixed eight missed the [one-point tolerance](MenuProtocol.md) on digits. The learned eight included 14 of 15 full-grid validation winners. All three searches exceeded the old-task limits in two of 15 test blocks. A block fails if old cross-entropy increases by more than 0.075 nats or more than 10% of old predictions change.

**Giving each method its own eight trials changes the comparison.** On USPS, projection scored 34.38% with the fixed eight and 45.42% with its own eight, with zero old-task failures in the latter case. The two PCA shortlists each had one failure there. Moving from 105 to eight candidates reduces the counted updates from 3,150 to 240. We restricted a common sweep and did not measure a corresponding wall-clock speedup. These are small-model results.

[Sections 11–12](paper.pdf) report the failures and the replay controls. Section 13 and the [Lean proof](Muon.lean) check a [known symmetry](Prior.md) of full-matrix Muon. A fixed orthogonal rotation leaves the trajectory unchanged after undoing the rotation in exact arithmetic, provided gradients, momentum and scalar schedules correspond. Reduced precision and unmatched state can break the agreement.

## Start with an offline check

Use Python 3.11 or newer and NumPy (tested with 2.3.2). Run in a fresh, unpacked directory. Leave assertions enabled. No network, model, compiler or language data is needed for this check.

```sh
python -B verify.py
python -B tables.py
```

The first command checks the SHA-256 manifest, runs numerical tests and reconstructs summaries from both studies. It includes the [eight-trial menus](menus.json), [new scores](menu_scores.json.gz), [independent selection check](menu_report.py) and [extra replay control](half.py) for Tables 3 and 4. The second command compares all 28 rows in the LaTeX tables with the archived [Typst source](paper.typ). It independently recomputes Tables 1 and 2 and the prediction counts from [scores.json.gz](scores.json.gz) and [wide.json.gz](wide.json.gz), then checks Tables 3 and 4 against the follow-up measurements. [report.py](report.py) and [expanded.py](expanded.py) print arm-level retention, failures and runtimes. [sensitivity.py](sensitivity.py) gives feasibility counts and additional comparisons. Exact times and choices under a wall-clock cutoff can vary.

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
lake env leanchecker -v Muon
```

The local run used Lean 4.36.0, mathlib revision fc4f59e577feb1a4956671bc04ac18aaaf8cd842, and cached dependencies. Four original targets built in version 1.0. The fifth adds the Muon check. Each project module was replayed against its imports. This does not recheck mathlib from first principles. The compiler suggests the newer module layout on import. The exported checks use only propext, Classical.choice and Quot.sound, or subsets thereof. There are no project axioms or proof placeholders.

| Paper | Checked declarations in namespace Teach (original results) | Scope |
|---|---|---|
| Lemma 1 and Theorem 2 | [Certificate.lean](Certificate.lean), crossings, block_test, budget, build, ungrouped, raw_lower, principal_criterion | Real finite families, arbitrary rows and zero rows, signed proportional classes, strict width, compression, explicit witnesses and all weighted histories. The input s to the Lean criterion is a vector of **squared** sines. The old vectors P are projections of the principal family. |
| Lemma 1 and Corollary 3 | [Radii.lean](Radii.lean), radii, small | Finite distinct-scale cancellation by direct elimination, and the small-gradient implication. The finite theorem uses radii divided by the stabilizer. |
| Theorem 4 | [Limits.lean](Limits.lean), dwell, triangular, auxiliary_injective | Constant-run limits with variable bounded incoming state, Cesàro control given a vanishing envelope, and injectivity of a small residual projection's complement. |
| Theorem 5 and examples | [Gain.lean](Gain.lean), variance, turn, plane, gain, frontier, twoLayer, coupled, carry, indistinguishable | Spectral scalar optimization, achievable plane bounds, first-step gain inequality, and counterexample algebra. |

The general principal vector decomposition, orthogonal extension to unused old dimensions, general signed-class construction for positive stabilizer, angle transformations, convex hull argument, and full matrix optimizer realization remain paper proofs. The Lean result is a criterion in principal coordinates. It does not certify data, neural networks, source-to-binary translation, or numerical accuracy.

## Rebuild the paper

Version 1.1.1 typesets the same study as an independent JMLR-style preprint. The results, measurements, five Lean modules and proof boundaries are unchanged. The [LaTeX source](paper.tex) builds [the current PDF](paper.pdf). The [earlier source](paper.typ) is retained as an input to the table check. Its matching [v1.1.0 PDF](https://github.com/Myles-Li/adam-subspace-limits/blob/v1.1.0/paper.pdf) remains available.

Use Python 3.11 or later, Tectonic 0.17.0 on PATH and the [pinned official style](BUILD.md). In an isolated environment, from this directory run

~~~sh
python -m pip install -r requirements.txt
python -B get_style.py
python -B build.py
python -B check_pdf.py
~~~

The style is downloaded from its upstream repository and verified before use. The first build can fetch TeX resources. For a separate offline rebuild use `python -B build.py --cached --output rebuilt.pdf` followed by `python -B check_pdf.py rebuilt.pdf`. The checksums refer to the published bytes. See [BUILD.md](BUILD.md) for the exact inputs and diagnostics.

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

## Eight trial budgets on unseen transfers

The [fixed protocol](MenuProtocol.md) separates development from evaluation. [menus.py](menus.py) learns each method's own eight candidates using only old validation results. [menus.json](menus.json) fixes the lists and the grid indexing. I is unchanged coordinates, S is clipped PCA scaling, P freezes the largest-variance quarter of readout columns in the principal basis, R adds a full old batch and H splits the original batch size equally between old and new. All layers update. Every reported list gets an unchanged checkpoint for free. Each group of eight costs 240 fine-tuning steps. R uses twice as many examples. Matching the number of trials does not match runtime or offline search cost.

Run `python -B menu_report.py` for paired differences, individual failures, the stricter selection rule and all control lists. [menu_scores.json.gz](menu_scores.json.gz) contains only aggregate metrics and verification metadata. [menu_controls.py](menu_controls.py) reconstructs the development choices separately and compares validation scores against 4,096 common random eight-trial draws and checks what happens when omitting a development source. This additional diagnostic does not change the locked decision.

To retrain, use local data only as permitted by each source. The reader must obtain the training files. [fetch_menu.py](fetch_menu.py) downloads them on explicit invocation, or put unmodified files in the data directory under the names in its hash table. Python 3.12 with PyTorch 2.6.0+cu118 and NumPy 2.3.3 was used for tagging. Python 3.13, PyTorch 2.8.0+cpu and NumPy 2.3.2 were used for digits. The two Python executable names below stand for those environments. Replace them with local paths. For an offline check only the first section is needed.

```sh
python -B fetch_menu.py data
python -B menus.py
python-pos -B menu_run.py val it-pt data scores --device cuda
python-pos -B menu_run.py val nl-pl data scores --device cuda
python-digits -B menu_run.py val mn-us data scores
python -B menu_report.py validation scores
python-pos -B menu_run.py test it-pt data scores --device cuda
python-pos -B menu_run.py test nl-pl data scores --device cuda
python-digits -B menu_run.py test mn-us data scores
python -B menu_report.py scores
```

Start with an empty scores directory. These commands fit 6,420 nonzero candidates before the test reruns. A single cell can be run by adding `--seed 103` to both stages for a task. The final full report needs all cells. The test command rebuilds the checkpoint on the same device and checks weights, splits, minibatches and validation results. The independent report checks choices. To generate an archive from new scores, combine the JSON objects under their file stems as keys and gzip the resulting JSON without sorting the inner keys. The validation hashes depend on their insertion order. For a separate implementation of the winner checks run the following from the unpacked directory.

```sh
python-pos -B menu_replay.py data it-pt --device cuda --extra
python-pos -B menu_replay.py data nl-pl --device cuda --extra
python-digits -B menu_replay.py data mn-us --extra
```

This replay uses the archived selections by default. Supply `--scores scores` to check a fresh run instead. It shares the model and framework, reparses raw files, regroups parameters by name, recomputes changes of coordinates, refits selected models and scores with double-precision log probabilities. The optional extra checks include rejected own-list candidates and the S box on validation. When using the bundled scores, they also recheck the post hoc H trials below. Fingerprint comparisons are exact. Driver or backend changes can alter the original checkpoints. A score tolerance of 0.00005 is used only after matching the inputs and weights.

### Extra replay check

The original H control (labeled H own by the report) borrowed R's rates. A post hoc stress test gives H its own portfolio (same greedy objective, 1,365 new development trials) and the eight shared scalar rates. This addresses the risk that a list learned with twice the examples handicaps the equal-example control. The two lists share two settings, so the additional test tasks use 14 distinct trials per block. The precommitted comparisons are unchanged. The offline command `python -B half.py` checks the choices and prints the extra results from [half.json.gz](half.json.gz).

To refit H, also obtain the English and German files described above and install scikit-learn for the two original digit shifts. Use a new directory for the output and run the commands in order. Use the GPU environment for tagging and the CPU environment for the images. This script uses the device for each task specified in the study.

```sh
python-pos -B half.py dev pos data hlogs
python-digits -B half.py dev shift data hlogs
python-digits -B half.py dev turn data hlogs
python -B half.py lists hlogs
python-pos -B half.py val it-pt data hlogs
python-pos -B half.py val nl-pl data hlogs
python-digits -B half.py val mn-us data hlogs
python-pos -B half.py test it-pt data hlogs
python-pos -B half.py test nl-pl data hlogs
python-digits -B half.py test mn-us data hlogs
```

Run `python -B half.py pack hlogs` only in a separate working copy. It writes a new half.json.gz next to the script. The original manifest refers to the distributed bytes. The extra control checks its old baselines and shared scores against the archives. To compare with these exact measurements, use the listed environments. Neither this check nor the random-list diagnostic is a new independent test.

## Rotation control

[Muon.lean](Muon.lean) proves a known symmetry for the real-arithmetic finite polynomial implementation. `MuonCheck.ns_rot` and `dir_rot` cover rectangular matrices and the transpose branch. `update_rot`, `history_rot` and `identical_back` include transported momentum, optional Nesterov mixing, matched scalar schedules and arbitrary finite lists of corresponding gradients. `both_rot` and `same_product` verify coupled updates for adjacent linear layers when both use this rule and the product derivative is supplied as a function of the product. This covers rank deficiency and zero gradients with the positive stabilizer used in practice. It does not verify floating-point code. Run `python -B muon_check.py` with CPU PyTorch for examples that distinguish arithmetic precision, block splits, stale state and a hybrid Adam readout.

## Credit and reuse

For reuse, cite *When can a change of basis protect old outputs under Adam?*, [v1.1.1](https://github.com/Myles-Li/adam-subspace-limits/tree/v1.1.1), link to the applicable license and identify any changes. Retain the notices and prior-work links. This project used OpenAI Codex for research, programming, proofs, experiments and writing.

* Original research code, Lean sources, build configuration and code snippets are offered under the [MIT license](LICENSE). The preprint helpers `build.py` and `check_pdf.py` and the blank template used to start the manuscript retain their [separate MIT notice](STYLE-LICENSE). Keep the applicable copyright and permission notices. The official JMLR style is an external dependency with its own upstream notices. The dependency manifest is build metadata referring to external projects.
* Original paper text, source, tables, Markdown and any original compilation rights in the aggregate measurements are offered under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Plain facts and hashes carry no additional restriction from us.
* Third-party data and packages retain their own terms. No corpus text, image samples, features, model weights or third-party source trees are included. See Universal Dependencies [English EWT](https://universaldependencies.org/treebanks/en_ewt/) and [German GSD](https://universaldependencies.org/treebanks/de_gsd/) (CC BY-SA 4.0, respective treebank contributors). The scikit-learn digits data come from E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI, CC BY 4.0. The image shifts and rotations are applied locally. In the v1.1.0 PDF the embedded Libertinus font subset is subject to the [SIL Open Font License](https://github.com/alerque/libertinus/blob/master/OFL.txt). External works and hyperlinks are excluded from the project licenses.

In that earlier PDF the New Computer Modern Math Book subset retains the [GUST Font License](https://tug.org/fonts/licenses/GUST-FONT-LICENSE.txt), copyright 2019-2026 Antonis Tsolomitis. The v1.1.1 PDF embeds [Latin Modern](https://ctan.org/pkg/lm) subsets under the GUST Font License and [AMSFonts](https://ctan.org/pkg/amsfonts) subsets under the SIL Open Font License, including Computer Modern and MSBM (copyright 1997, 2009 American Mathematical Society). Font files are not supplied separately.

The follow-up uses the r2.16 training files of [Italian ISDT](https://github.com/UniversalDependencies/UD_Italian-ISDT/tree/r2.16) (CC BY-NC-SA 3.0), [Portuguese Bosque](https://github.com/UniversalDependencies/UD_Portuguese-Bosque/tree/r2.16) and [Dutch Alpino](https://github.com/UniversalDependencies/UD_Dutch-Alpino/tree/r2.16) (both CC BY-SA 4.0), and [Polish LFG](https://github.com/UniversalDependencies/UD_Polish-LFG/tree/r2.16) (GPL 3.0), with credit to the respective treebank contributors. The digit sources are LeCun, Cortes and Burges' [MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) and the [USPS training data hosted by LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass.html#usps). We make no grant over the datasets or externally hosted material. Check applicable terms before downloading. No training records, model outputs per example or model artifacts are included.
