#import "../template.typ": t3, tbd

#heading(numbering: none)[4 Experiments]

#heading(numbering: none)[4.1 Dataset]

The study uses the Baikal subset of PACTraD @pactrad, released on Zenodo
(record 20475463) as twelve compressed archives totalling 41.55 GiB, with
annotations for 116,973 frames. Each annotation row carries six fields and no
camera or sequence identifier, which is the origin of the reconstruction problem
in Section 3.3. The background class is not homogeneous: `no_animals` collects
frames without an animal, including the hard negatives that carry a box around a
false positive.

Archive handling is part of the method only insofar as it affects counts. The
originally downloaded deer archive was truncated at end of file and was repaired
from its intact members; the remaining classes were recovered selectively from
the compressed archives using the central directory, so that only members
referenced by the annotation file were transferred. Deer was capped at twelve
frames per burst during recovery, roughly three times the number that survives
pruning, and all 1,994 deer bursts were retained. No other class was subsampled
at this stage.

#figure(
  t3(
    ([Stage], [Frames]),
    (
      ([Raw annotations], [116,973]),
      ([Active after routing (P1)], [35,923]),
      ([Train, before pruning], [26,665]),
      ([Rescue filter (0.15–0.30)], ([$-110$])),
      ([Grouped pruning ($R = 0.40$)], ([$-10,622$])),
      ([Train, final], [*15,933*]),
      ([Validation, whole], [3,678]),
      ([Test, whole], [5,580]),
      ([Total kept], [*25,191*]),
    ),
    align: (left, right),
  ),
  caption: [
    Frame accounting from raw annotations to the final manifest. Pruning is
    applied to the train split only.
  ],
) <tab:waterfall>

@tab:distribution gives the resulting distribution. Training is capped for the three
majority classes and untouched for the five minority classes; validation and
test keep their natural composition. The ratio between the largest and the
smallest class falls from 413.2:1 in the raw annotations to 30.5:1 in training.

#figure(
  t3(
    ([Class], [Train], [Val], [Test], [Share]),
    (
      ([`wolf`], [127], [35], [34], [0.80%]),
      ([`lynx`], [290], [51], [61], [1.82%]),
      ([`badger`], [616], [88], [160], [3.87%]),
      ([`hare`], [1,592], [217], [331], [9.99%]),
      ([`boar`], [1,682], [226], [337], [10.56%]),
      ([`bear`], [3,875], [718], [1,224], [24.32%]),
      ([`deer`], [3,875], [984], [1,400], [24.32%]),
      ([`no_animals`], [3,876], [1,359], [2,033], [24.33%]),
      ([*Total*], [*15,933*], [*3,678*], [*5,580*], []),
    ),
    align: (left, right, right, right, right),
    widths: (2.0fr, 1fr, 0.95fr, 0.95fr, 0.95fr),
    size: 7.7pt,
  ),
  caption: [
    Final class distribution. `Share` is the fraction of the train split; the
    last row gives the per-split totals.
  ],
) <tab:distribution>

#heading(numbering: none)[4.1.1 Dataset characteristics]

Three properties of the archive motivate the pipeline and are visible before any
model is trained. Detection availability is class-dependent to a degree that
rules out a single global threshold: `hare` is boxed in only 7.3% of its frames
and `badger` in 50.3%, while `deer`, `boar`, and `bear` are boxed in more than
98%. Temporal redundancy is concentrated in the majority classes: `deer` averages
42.9 frames per burst and `bear` 93.2, against fewer than ten for the tail
classes. Finally, 99.87% of adjacent frame pairs share a resolution and the mean
box IoU between adjacent frames is 0.9363, which is the quantitative justification
for treating bursts, rather than frames, as the unit of splitting and pruning.

Two further properties are handled by preprocessing rather than analysed as
signals. The archive mixes several native resolutions, so every frame is
resampled to $384 times 384$ and camera clustering is performed per native
resolution before resampling. Colour mode also varies: day frames are RGB, while
infrared frames are effectively grayscale with a different noise spectrum.
Rather than estimating the day-night mix per class, the augmentation applies
colour jitter and grayscale dropout only where they are meaningful, so that a
class observed mostly at night is not perturbed with colour changes its frames
never exhibit. The consequence is that Path B, which contains the frames the
detector missed, is not a uniform sample of the archive: it over-represents small
animals and nocturnal scenes, which is precisely the subset the rescue path
exists to classify.

#heading(numbering: none)[4.2 Experimental protocol]

*Splits.* Validation is disjoint in reconstructed camera clusters and measures
generalisation to new locations; test is disjoint in bursts but may share
locations with training and therefore measures generalisation to new events at
known cameras. Reporting both separates two failure modes that a single split
would confound.

*Metrics.* Because deer is pre-pruned before splitting, the class prior of the
evaluation sets differs from that of the original benchmark. Accuracy and
weighted F1 would therefore reward the majority classes. The primary metric is
macro F1 over the eight classes; balanced accuracy and per-class recall are
reported alongside it, with `wolf`, `lynx`, `badger`, and `hare` singled out
because they are the classes on which the design decisions act.

Evaluation is reported at two levels. Frame-level metrics use the single-frame
prediction of each kept frame and describe the classifier; sequence-level
metrics aggregate the burst as in Section 3.5 and describe the deployed system.
The two are not interchangeable. A gain at sequence level without a gain at
frame level indicates that aggregation is compensating for classifier errors
rather than removing them, which is exactly the case the paired comparison of
Section 4.3.4 is designed to expose.

*Models.* @tab:matrix lists the configurations. M1 is the non-deep comparator; M2a
and M2b differ only in backbone; M3a and M3b apply the same trained classifier
and differ only in the aggregation rule, so the comparison in Section 4.3.4 is
paired.

#figure(
  t3(
    ([ID], [Configuration], [Purpose]),
    (
      ([M1], [frozen embedding, XGBoost], [non-deep bound]),
      ([M2a], [ConvNeXt V2-Tiny, dual-path], [light fine-tuning]),
      ([M2b], [DINOv2-Base, dual-path], [self-supervised capacity]),
      ([M3a], [M2 + calibration + pooling], [aggregation baseline]),
      ([M3b], [M2 + calibration + Sugeno], [reliability weighting]),
    ),
    align: (left, left, left),
    size: 7.4pt,
    widths: (0.7cm, 1.3fr, 1fr),
  ),
  caption: [
    Experimental matrix. Every M2 row applies logit adjustment; M3a and M3b
    reuse the same classifier weights and differ only in the aggregation rule.
  ],
) <tab:matrix>

All runs share one seed (42), one augmentation configuration
(@tab:augmentation), and one split manifest. The temperature scalars and the
logit-adjustment exponent are fitted on validation; the test split is evaluated
once per configuration.

*Preprocessing.* The kept manifest is materialised as a $384 times 384$ RGB
corpus in 13 WebDataset shards with one JSON sidecar per sample, and the write
completed with zero failed samples. `index.parquet` stores the shard, the key,
the split, the route, and twelve region-of-interest features, of which nine are
the tabular inputs of M1. The comparator and the deep models therefore read
byte-identical pixels, so a difference between M1 and M2 is a difference of
representation rather than of preprocessing. The two leakage invariants are
re-checked against the manifest before every run: a burst that appears in two
splits, or a validation class with no frames, invalidates the manifest.

#heading(numbering: none)[4.3 Results]

#heading(numbering: none)[4.3.1 Curation audit]

The manifest satisfies both leakage constraints by construction and the check is
part of the build: no burst contributes frames to more than one split, and no
camera cluster contributes to both training and validation. Every class is
present in every split. Validation coverage ranges from 10.0% (`badger`, `hare`,
`boar`, `bear`) to 16.9% (`wolf`), and test coverage from 15.0% (`boar`, `deer`)
to 18.2% (`badger`). The five minority classes lose no frames to grouped
pruning; the entire reduction falls on `bear`, `deer`, and `no_animals`, which
are capped at 3,875–3,876 frames each. The training split retains 15,933 of
26,665 frames, within the 14,000–16,000 budget that the compute environment
supports.

Two design choices were fixed by measurement rather than by preference. Flat
per-burst caps were replaced by class-quota water filling because a flat cap of
twenty frames per burst reduced `bear` from 5,052 to 334 training frames: the
class has only 77 bursts, three of which hold more than a thousand frames each,
so a cap on bursts is a cap on the class. Average linkage in the camera
clustering was replaced by complete linkage because average linkage chained
low-contrast infrared backgrounds and merged 98.6% of `wolf` and 98.9% of `hare`
into one cluster.

#heading(numbering: none)[4.3.2 Routing audit]

Hybrid routing raises Path A coverage for every class and does so most strongly
where the detector is weakest. `wolf` moves from 93.2% to 99.0%, `badger` from
59.6% to 63.5%, `hare` from 10.9% to 13.8%, and `no_animals` from 22.2% to
38.2%. `deer`, `boar`, and `bear` are unchanged at or above 99.8%, which
confirms that the rescue branch does not disturb classes the detector already
handles. The confidence filter then removes 110 rescued animal crops from
training, 0.4% of the pre-prune train split, all of them from the 0.15–0.30 band
that the infrared audit identified as vegetation false positives.

#heading(numbering: none)[4.3.3 Classification]

@tab:classification reports macro F1, balanced accuracy, and per-class recall on
the validation split. The comparison is read in two directions. M2a and M2b
against M1 isolate the effect of a fine-tuned representation relative to a frozen
one, with curation held constant. Per-class recall on `wolf`, `lynx`, `badger`,
and `hare` shows whether a gain is concentrated in the tail or absorbed by the
head classes, which macro F1 alone cannot distinguish from a uniform
improvement.

#figure(
  t3(
    ([Model], [F1], [Bal.], [`wolf`], [`lynx`], [`badger`], [`hare`]),
    (
      ([M1], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd]),
      ([M2a], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd]),
      ([M2b], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd], [#tbd]),
    ),
    size: 7.6pt,
    align: (left, center, center, center, center, center, center),
    widths: (1.15cm, 0.8fr, 0.75fr, 0.8fr, 0.8fr, 0.95fr, 0.8fr),
  ),
  caption: [
    Macro F1, balanced accuracy, and per-class recall on the location-disjoint
    validation split.
  ],
) <tab:classification>

#heading(numbering: none)[4.3.4 Burst aggregation]

@tab:aggregation compares uniform pooling, confidence-weighted pooling, and the Sugeno
rule base on the same classifier weights and the same calibrated logits. The
question is not whether aggregation helps in general but whether a two-signal
reliability weight changes the sequence decision beyond what calibrated
confidence already provides. Agreement between frame-level and sequence-level
predictions is reported as a secondary outcome, because a method that changes
many decisions without improving the tail is not evidence of reliability.

Because the three rules share classifier weights, logits, and temperature
scalars, the comparison is paired at the level of the burst: the same event is
predicted three times, once per rule, and only the rule changes. A paired design
removes the between-burst variance that dominates an unpaired comparison on
bursts of very different length, and it makes a sign count on per-burst
correctness interpretable without an additional variance model.

#figure(
  t3(
    ([Aggregation], [F1], [Bal.], [Δ vs frame], [Critical]),
    (
      ([Uniform pooling], [#tbd], [#tbd], [#tbd], [#tbd]),
      ([Confidence-weighted], [#tbd], [#tbd], [#tbd], [#tbd]),
      ([Sugeno, 27 rules], [#tbd], [#tbd], [#tbd], [#tbd]),
    ),
    size: 7.6pt,
    align: (left, center, center, center, center),
    widths: (1.5fr, 0.75fr, 0.8fr, 0.9fr, 0.9fr),
  ),
  caption: [
    Aggregation on the test split: macro F1, balanced accuracy, change relative
    to single-frame prediction, and the share of frames in critical review. All
    rows share the same classifier and temperature scalars.
  ],
) <tab:aggregation>

#heading(numbering: none)[4.3.5 Ablations]

@tab:ablation isolates the two curation decisions that Section 4.3.1 motivates
quantitatively, and the training decision that acts on the tail. Each
ablation is run on the same backbone and the same seed, so the difference is
attributable to the rule under test. The linkage ablation is evaluated by the
number of classes that remain representable in validation, since chaining
manifests first as an empty or near-empty validation class. The pruning ablation
is evaluated by macro F1, since it trades training volume against class
coverage.

#figure(
  t3(
    ([Ablation], [Setting], [F1], [Classes]),
    (
      ([Camera linkage], [average, 0.25], [#tbd], [#tbd]),
      ([Camera linkage], [complete, 0.10], [#tbd], [8 / 8]),
      ([Train pruning], [flat burst cap], [#tbd], [8 / 8]),
      ([Train pruning], [water filling, $R = 0.40$], [#tbd], [8 / 8]),
      ([Logit adjustment], [off], [#tbd], [8 / 8]),
      ([Logit adjustment], [on], [#tbd], [8 / 8]),
    ),
    align: (left, left, center, center),
    size: 7.6pt,
    widths: (1.3fr, 1.5fr, 0.7fr, 0.8fr),
  ),
  caption: [
    Curation and training ablations on the validation split. `Classes` counts
    the classes with at least one validation frame.
  ],
) <tab:ablation>

#heading(numbering: none)[4.4 Discussion]

The three audits act on different parts of the same distribution, and reading
them together is more informative than reading them apart. Curation removes
10,622 training frames, all of them from `bear`, `deer`, and `no_animals`;
routing removes 110 rescued crops and otherwise changes no frame count, only the
geometry in which a class is represented. The two decisions therefore do not
compete for the same budget:
pruning frees compute that would otherwise be spent on near-duplicate head
frames, and routing spends none of it, because a rescued frame occupies a Path B
slot that exists either way.

The binding constraint is class coverage, not volume. Equalising class counts
would have removed a similar number of head frames, but without a group rule it
can empty a burst and leave the aggregation stage with events represented by a
single frame. Water filling reduces volume while keeping every class present and
every retained burst long enough to aggregate. Routing, in turn, would be
pointless without the shared head, because five `lynx` and sixteen `wolf` frames
are not enough to train a second classifier; it is the coupling of the two that
makes the tail representable. The design is therefore a set of coupled
constraints rather than four independent improvements, which is also why the
ablations of Section 4.3.5 change one decision at a time on the same manifest.

#heading(numbering: none)[4.5 Threats to validity]

*Class prior.* Deer is pre-pruned before splitting, so its share of validation
and test is roughly a quarter rather than the three quarters it holds in the
full benchmark. Comparisons with published PACTraD numbers are therefore
protocol-level, not numerical, and the primary metric is macro F1. This is a
deliberate trade: keeping 85,528 deer frames would have required transferring and
processing the entire deer archive for a class that pruning would reduce to
3,875 training frames in any case.

*Location proxy.* Camera identity is inferred from background hashes, not
observed. Two cameras with near-identical backgrounds at the same resolution may
merge, and one camera that changes resolution is split. Both errors make the
validation split more conservative than intended, not less.

*Single seed.* All runs use one seed. Differences smaller than the seed-to-seed
variation of a fine-tuning run should not be interpreted, which is why the
aggregation comparison is paired on identical weights.

*Frozen comparator.* M1 uses a frozen backbone by design. Its result is a lower
bound on the non-deep approach rather than a tuned competitor.

*Burst boundaries.* Burst reconstruction uses a fixed IoU threshold of 0.50 on
the first box. An animal that moves faster than the threshold between frames is
split into two bursts, and two animals that occupy the same area are merged.
Both errors break the grouping that the split relies on, and both are more
likely in the classes with the fewest frames, where the boundary estimate rests
on the least evidence.

*Annotation noise.* The label is attached to the frame, not to the event, and
`no_animals` mixes genuinely empty frames with unlabelled animals. A frame
labelled as background that contains a `hare` contributes a false negative that
no loss function can recover. Keeping boxed false positives as hard negatives
partially mitigates the ambiguity, but it does not remove it.
