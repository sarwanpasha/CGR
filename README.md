# CGR

Position-pyramid chaos game representation (CGR) features for DNA sequence classification.

A frequency chaos game representation (FCGR) of order k is a table of k-mer counts. It records how
often each k-mer occurs but not where. This code counts k-mers at several position resolutions
(whole sequence, 4 bins, 16 bins, 64 bins, single positions) and gives each resolution, called a
level, its own small branch of a network. Coarse levels capture composition-like signals, and fine
levels capture motifs at fixed positions such as splice sites.

## Install

Python 3.7 or later.

```bash
git clone https://github.com/sarwanpasha/CGR.git
cd CGR
pip install numpy scikit-learn        # enough for the quick start
pip install -r requirements.txt       # everything, including PyTorch and the foundation-model baselines
```

## Quick start on synthetic data

The demo needs no data download and only numpy and scikit-learn. It takes a few seconds on a laptop.

```bash
python demo_synthetic.py
```

It simulates sequences of 200 nt in 2 classes. In class 1 the motif `GTAA` is planted near the middle
of the sequence with a positional spread of 2 nt, 20 nt, or at a random position. For each case it
prints the test MCC of every level on its own and of all levels combined:

```text
levels (k, bins); 0 bins means one bin per position: [(5, 1), (4, 4), (3, 16), (3, 64), (2, 0)]
features per level for L=200: [1024, 1024, 1024, 4096, 3200]
motif position            (5,1)    (4,4)   (3,16)   (3,64)    (2,L)  combined
spread 2 nt               0.350    0.590    0.769    0.782    0.496     0.828
spread 20 nt              0.374    0.471    0.350    0.200    0.060     0.528
random                    0.334    0.290    0.160    0.066    0.036     0.354
```

How to read it: level `(5,1)` alone is the plain FCGR. When the motif sits at a nearly fixed position,
the fine levels are far better than the plain FCGR. When its position varies more, coarser levels take
over. The combination follows the best level in every case, so one feature set serves all three.
Exact numbers can differ slightly between library versions.

## Use the features in your own code

```python
import numpy as np
from cgr_features import feat, dims, norm

train_seqs = ["ACGT...", ...]          # equal-length DNA strings
test_seqs  = ["TTGA...", ...]
L = len(train_seqs[0])

X  = np.stack([feat(s, L) for s in train_seqs])    # log(1 + count), all levels concatenated
Xt = np.stack([feat(s, L) for s in test_seqs])
X, Xt = norm(X, Xt)                                # standardize with training statistics
print(dims(L))                                     # number of features per level
```

`feat(s, L, levels)` accepts a custom list of `(k, bins)` pairs, where `bins = 0` means one bin per
position. Any classifier can be trained on `X`. `train_pyramid.py` contains the per-level network.

## Train on your own data

Put two FASTA files in `data/nt/`, named `<task>_train.fna` and `<task>_test.fna`. Each header must
end with `|<integer label>`, and all sequences of a task must have the same length:

```text
>seq1|0
ACGTTGCA...
>seq2|1
GGCATCGA...
```

```bash
mkdir -p results emb logs
python train_pyramid.py <task> base 0      # pyramid network, seed 0
python train_cnn.py <task> 0               # one-hot CNN branch for fixed-position tasks
```

Each run prints the test accuracy and MCC and writes a JSON summary and the test probabilities to
`results/`. A GPU is used if available and is not required.

The 18 tasks of the Nucleotide Transformer benchmark can be exported to this format from the Hugging
Face dataset `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`.

## Full pipeline

```bash
for s in 0 1 2; do for v in base r2 k6 k6w_lr3; do python train_pyramid.py enhancers $v $s; done; done
python fm_embed_probe.py dnabert2 enhancers          # frozen DNABERT-2 embeddings and a linear probe
python train_pyramid.py enhancers fuse_dnabert2 0    # pyramid with the embeddings as an extra branch
python fm_finetune.py dnabert2 enhancers 0 3         # full fine-tuning baseline
python hybrid_ensemble.py                            # probability-level ensembles over variants and seeds
```

The ClinVar scripts expect, under `data/cv/`, the files `clinvar.vcf.gz` (GRCh38),
`gencode.v44.annotation.gtf.gz` and `GRCh38.primary_assembly.genome.fa.gz`.

## Files

| File | Purpose |
| --- | --- |
| `demo_synthetic.py` | Quick start on simulated sequences |
| `cgr_features.py` | Pyramid k-mer counts, FASTA reader, standardization |
| `train_pyramid.py` | Per-level pyramid network (variants `base`, `r2`, `k6`, `k6w_lr3`, `fuse_<model>`) |
| `train_cnn.py` | One-hot dilated CNN branch |
| `hybrid_ensemble.py`, `aggregate.py` | Ensembles and result tables |
| `fm_embed_probe.py`, `fm_finetune.py` | Foundation-model baselines (frozen probe, full fine-tuning) |
| `kmer_baselines.py` | Gapped k-mer, weighted CGR and plain FCGR baselines |
| `leakage_audit.py` | Train/test similarity check |
| `strand_linear.py` | Strand-specific versus reverse-complement-merged k-mers |
| `efficiency.py` | Parameter counts and inference speed |
| `clinvar_splice_variants.py`, `clinvar_spliceai_baseline.py` | Scoring of ClinVar variants near splice junctions, and the SpliceAI comparison |
| `combine_stats.py` | Average the pyramid ensemble with a fine-tuned foundation model, with paired bootstrap intervals |
| `level_ablation.py` | Train on one pyramid level at a time (resolution spectrum of a task) |
| `positional_spread.py` | Positional spread of the most discriminative k-mers and their best bin width |
| `region_contrast.py` | Whole-window, binned, shuffled-bin, center/flank and left/right k-mer counts |
| `orientation.py` | Re-orient windows by gene strand, by TSS side or at random, and retrain |
| `window_profile.py`, `window_layout.py` | GC and CpG content along the window per class, and genomic layout of the windows |
| `train_overlap.py`, `train_fold.py` | Variants with half-shifted bins and with strand-folded features |
| `comparators.py` | Positional FCGR (moments), oligo-kernel features and weighted-degree features as comparators |
| `controls.py` | Validation-selected single level, and GC-matched positive and negative windows |
| `equal_ensembles.py` | Ensembles of equal size from stored probabilities |
| `clinvar_pr.py`, `cv_extra.py` | Precision-recall on the ClinVar stratum, overlap with training windows, MaxEntScan baseline |
| `final_report.py` | Print the numbers behind the tables from stored result files |
| `encode_peaks.py` | Peak-centred and edge-anchored windows from ENCODE K562 peak files, with GC-matched negatives |
| `mfass_splice.py`, `mfass_spliceai.py`, `mfass_pangolin.py`, `mfass_mmsplice.py` | Score experimentally measured splicing variants (MFASS) with the splice-site models and MaxEntScan, and the SpliceAI, Pangolin and MMSplice comparisons |
| `vexseq_splice.py`, `vexseq_specialized.py` | Score Vex-seq variants with the splice-site models and MaxEntScan, and the SpliceAI, Pangolin and MMSplice comparisons |
| `enc_digest.py` | Summary of level selection on the peak-centred windows |
| `summit_ensemble.py` | Pyramid ensemble and CNN branch against fine-tuned foundation models on the summit-centred windows, with paired bootstrap intervals |
| `fusion_all.py` | Ensemble of all fine-tuned runs of DNABERT-2 and NT-v2 with and without the pyramid as a third member, per task, with paired bootstrap intervals of the gain |
| `interpret_motifs.py` | Interpretation of a linear model on the pyramid features: recovery of the consensus motif of the assayed factor, localization of the weight around the window center, and the consensus around the strongest position |
| `cofactor_screen.py`, `run_cofactor.sh` | Cofactor screen: motif of another factor in the weights of each factor, compared with ChIP-seq co-occupancy |
| `cofactor_novel.py`, `cofactor_seqcheck.py` | Candidate partners among the JASPAR motifs of factors outside the screen, and their sequence evidence in the bound windows: occurrence against unbound windows, preferred spacing and overlap with the motif of the assayed factor |
| `audit_digest.py` | Position of the weight of the linear model for every task of a benchmark: concentration, center, left half and edges |
| `promoter_check.py` | Class composition and position of the weight on the promoter tasks |
| `theory_spread.py` | Spread of the motif position around the peak summit for each factor experiment, compared with the bin width of the level selected on validation data |
| `lowdata.sh`, `lowdata_digest.py` | Training with 500, 2,000 and 8,000 sequences for the pyramid and for the fine-tuned foundation models, with training times, and the summary table |
| `mapsy_splice.py`, `mapsy_specialized.py`, `mapsy_report.py`, `mapsy_check.py` | Locate MaPSy constructs on hg19, score the exonic variants with the splice-site models and MaxEntScan, add the SpliceAI, Pangolin and MMSplice comparisons, and report correlations with bootstrap intervals (`mapsy_check.py`). The MaPSy data are distributed by CAGI under a data use agreement and are not included |
| `mapsy_interpret.py` | Which exonic 5-mers drive the pyramid score on the MaPSy variants, compared with the measured loss of splicing, with SpliceAI, Pangolin and MMSplice, and with the weights of the linear model on the splice-site tasks |
| `anchor_check.py` | Intersect the benchmark histone-mark windows with ENCODE peaks to locate peak boundaries inside the windows |
| `theory_background.py` | Simulation of the optimal bin width under overdispersed and clustered background |
| `genomic_benchmarks.py` | Download the Genomic Benchmarks suite and write it in the task format |
| `fm_queue.sh` | Queue of fine-tuning runs that waits for an idle GPU |
| `results_digest.py` | Compact tables of the control, comparator, peak-centred and MFASS results |
| `theory_resolution_law.py` | Constants of the bin-width analysis |
| `synthetic_optimal_width.py`, `synthetic_pyramid_efficiency.py`, `synthetic_strand.py` | Simulations that check the analysis |

| `pyrx.py` | Pyramid network over the levels `base`, `r2` and `k6` with optional strand-mirror training, a fixed validation split and stored validation probabilities |
| `px_digest.py` | Selection among the pyramid runs on the validation split, and the test tables with paired bootstrap intervals |
| `fm_joint.py` | Fine-tuning of a foundation model with the pyramid features concatenated to its pooled embedding |
| `joint_digest.py` | Joint fine-tuning against plain fine-tuning, per model and task, with paired bootstrap intervals |
| `hist_motifs.py` | Factor motifs in the linear readout of each histone mark, centered across the marks |
| `pou_check.py` | Model-free check of those motif associations: motif scans of the peak windows against their matched negatives, against the other marks, and split by overlap with an H3K4me3 window |
| `peak_overlap.py` | Overlap of factor ChIP-seq peaks with the windows of each histone mark and of the Polycomb subunits, against the matched negative windows, with odds ratios and Fisher exact tests |
| `geo_peaks.py` | Peak files from a GEO supplementary archive lifted from hg19 to GRCh38 with a chain file and written in the form `peak_overlap.py` reads (used for HIF-1alpha ChIP-seq of hypoxic K562 cells, GSE142865) |
| `cv_timesplit.py` | Time-split check of the splice-site variant scores: ClinVar variants that were of uncertain significance in an earlier release and have since been classified, scored separately from variants that were already classified |
| `gwas_motif.py` | Enrichment of GWAS Catalog variants for red blood cell traits and for liver and lipid traits in enhancer-mark windows with and without the lineage motif, against all other traits and against the matched negative windows |
| `sigma_family.py` | Spread of each factor motif around the binding summit compared between cell lines for shared factors and across DNA-binding-domain families |
| `sigma_ctrl.py` | Control for the motif-spread comparison: centered spread from a Gaussian plus uniform fit, with matrix information content, length, hit fraction and centered weight removed |
| `pair_grammar.py` | Screen for fixed-spacing motif pairs around bound factor motifs: every JASPAR matrix scanned around each anchor, spikes replicated between cell lines |
| `clin_motif.py` | Non-coding ClinVar single-nucleotide variants inside bound factor motifs, scored by the change in log-odds |
| `mpra_motif.py` | Motif loss against saturation-mutagenesis reporter data and reporter effects of the ClinVar variants found by `clin_motif.py` |
| `fm_motif.py` | Fine-mapped trait variants inside bound factor motifs against reporter allelic skews (supplementary tables of Siraj et al.), with a liftover from GRCh37 and a control in the unbound windows |
| `k36_splice.py` | Annotated exon ends and E-box occurrences at 5 prime splice sites in histone-mark windows against the matched negatives |
| `splice_position.py` | Position of the exonic 5-mer effects along the exon, with split-half reliability |
| `splice_hexamers.py` | Exonic 6-mer effects against measured splicing changes and against published ESRseq scores |
## License

MIT
