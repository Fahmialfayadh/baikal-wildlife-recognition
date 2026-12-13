#import "../template.typ": t3, stage, arrow, tbd

#heading(numbering: none)[3 Method]

#heading(numbering: none)[3.1 Overview]

Figure 1 shows the four stages and the artefact that each one hands to the next.
The decomposition follows the four properties of Section 1 rather than a
conventional division into data, model, and evaluation. P1 decides which visual
evidence exists at all, P2 decides which evidence may be used for training and
which for evaluation, P3 maps evidence to class scores, and P4 combines the
scores of a burst into a single decision. @tab:mapping states the mapping
explicitly, including the section in which each response is measured.

#figure(
  block(width: 100%)[
    #align(center)[
      #block(width: 88%, inset: (x: 4pt, y: 3pt), radius: 1.5pt, stroke: 0.4pt + luma(120))[
        #text(size: 7.4pt)[Archive: 116,973 annotated frames, eight classes]
      ]
    ]
    #arrow
    #stage("P1 · Localization and routing")[
      Annotated boxes are kept; box-free frames pass through MDV6 at
      a threshold of 0.15 and are routed to Path A (crop) or Path B
      (full frame).
    ]
    #arrow
    #stage("P2 · Curation, split, and pruning")[
      Bursts and camera clusters are reconstructed from content;
      whole groups are split 75/10/15 and the train split alone is
      reduced by class-quota water filling.
    ]
    #arrow
    #stage("P3 · Dual-path classification")[
      One backbone and one eight-way head consume Path A crops and
      Path B frames; logit adjustment compensates the residual tail.
    ]
    #arrow
    #stage("P4 · Calibration and burst aggregation")[
      Logits are temperature-scaled per path, aggregated with
      reliability weights, and annotated with a triage score.
    ]
  ],
  caption: [
    Four-stage pipeline. Each stage consumes the artefact produced by the
    previous one, so a failure at one stage is not repaired downstream by
    another.
  ],
) <fig:pipeline>

#figure(
  t3(
    ([], [Design response], [Measured evidence]),
    (
      ([P-i], [*metadata*: bursts, camera clusters], [0 leakage, 0 overlap]),
      ([P-ii], [*detection*: dual-path, $tau = 0.15$], [`wolf` 93→99%, `badger` 60→64%]),
      ([P-iii], [*redundancy*: water filling, train], [26,665→15,933; 413→30]),
      ([P-iv], [*reliability*: Sugeno, triage], [paired ablation (§4.3.4)]),
    ),
    align: (left, left, left),
    size: 6.9pt,
    inset-y: 1.4pt,
    widths: (0.85cm, 1.35fr, 1.15fr),
  ),
  caption: [
    From data property to design response. The last column states where the
    response is measured rather than assumed.
  ],
) <tab:mapping>

#heading(numbering: none)[3.2 P1: Localization and routing]

The input is a frame together with the boxes supplied by the annotation file,
where they exist. Frames that already carry at least one box are used as they
are; re-running a detector on them was found to remove correct annotations,
because the annotation boxes are small and low-contrast relative to what a
general-purpose detector expects. Frames without a box are passed through
MegaDetector V6 (`MDV6-yolov10-e`) at a threshold of 0.15.

The threshold and the routing rule were fixed after a calibration study on 467
stratified frames. Running the detector over all frames reduced `hare` detection
from 24.7% to 12.4% at a threshold of 0.20, which is why the annotated boxes are
kept rather than recomputed. On the subset without boxes, the same detector
recovered three of four `wolf` frames at 0.20 and eleven of seventy-five
`badger` frames at 0.15. A threshold of 0.15 therefore maximises rescue on the
tail while leaving the head classes untouched.

Two paths follow. In *Path A* the dominant box is selected by area times
confidence, expanded by 18% on each side, and cropped; the crop is resized to
$384 times 384$. In *Path B* the bottom 10% of the frame is removed, which
strips the timestamp banner that camera traps overlay, and the frame is resized
to the same size. Path B is a classifier input rather than a rejection: a frame
without a box is treated as evidence of an animal that the detector missed, not
as evidence of absence. The 18% margin is a compromise between two failure
modes: a tight crop cuts the ears and legs of a partially occluded animal, while
a wide crop re-introduces background that the detector was meant to remove. At
the median box size in the archive, 18% adds roughly one box-width of context
around each side, which is enough for species cues such as antlers and tail
posture without recovering an entire scene.

Rescued crops are filtered before training. A visual audit of nocturnal infrared
`wolf` frames separated true detections at confidence 0.41–0.44 from vegetation
false positives at 0.19–0.21. Animal crops obtained from the detector are
therefore kept only at confidence $>= 0.30$, while `no_animals` frames are
kept from 0.15 as hard negatives. The filter applies to the rescue source, not
to the annotated boxes. Read as numbers, the routing rule conserves every
annotated box, adds a small number of low-confidence detections on the tail
classes, and removes the band in which the detector is known to fire on
vegetation; the resulting coverage is reported per class in Section 4.3.2.

#heading(numbering: none)[3.3 P2: Curation, split, and pruning]

*Burst reconstruction.* Consecutive frames are grouped into a burst when they
share the class label and the resolution and when the intersection-over-union of
their first boxes is at least 0.50; frames without boxes are grouped with
adjacent box-free frames. The active population yields 5,327 bursts.

*Camera reconstruction.* A camera identifier does not exist, so a location proxy
is built from the background. Three representatives are taken from each burst
(first, middle, last by original row index). Each is converted to grayscale,
downscaled to $32 times 32$, and every animal box is dilated by 10% and masked.
The three masked canvases are combined by a NaN-aware mean, which fills the area
covered by the animal in one frame with background from another. The resulting
canvas is transformed with an orthonormal 2D DCT, the $8 times 8$ low-frequency
block is retained, and its 64 coefficients are binarised against their median,
giving a 64-bit perceptual hash.

Hashes are clustered separately per resolution using agglomerative clustering
with complete linkage and a normalised Hamming threshold of 0.10, that is, at
most six differing bits out of 64. Complete linkage is required rather than
average linkage: with average linkage at 0.25, low-contrast infrared bursts act
as bridges and pull 98.6% of `wolf` and 98.9% of `hare` frames into a single
cluster, which makes a location-disjoint validation split impossible. With
complete linkage the same classes split into three and eleven clusters
respectively.

A perceptual hash is a deliberately weak descriptor. It is chosen over a learned
embedding because it is deterministic, needs no GPU, and depends on the coarse
layout of the background rather than on its content, which is what distinguishes
two camera positions. Its weakness is complementary: a hash cannot match the same
location across day and night, which is why clustering is performed per
resolution and why the threshold is calibrated rather than assumed. The camera
identifier produced this way is a proxy, and Section 4.5 treats it as one.

*Split.* Whole camera clusters are assigned to validation, whole bursts to test,
and the remainder to training, in a 75/10/15 proportion. Validation is therefore
location-disjoint, while test is group-stratified but may share locations with
training. The two splits answer different questions: validation measures
generalisation to unseen cameras, test measures generalisation to unseen events
at known cameras. Neither split is undersampled.

Cluster assignment is greedy rather than random. Clusters are visited in
descending size, and each is added to validation while the class-coverage
constraint for that class is still unmet; a cluster that would push a class past
its 10% target is skipped and reconsidered for the test split. The procedure
terminates when every class has reached its target or when no remaining cluster
can be added without overshooting, which is why per-class validation coverage
ranges between 10.0% and 16.9% rather than being exactly 10% everywhere. The
constraint that matters is that no class is empty, because an empty validation
class makes both macro F1 and the temperature fit undefined.

*Pruning.* Only the training split is reduced. Given a retention rate
$R = 0.40$, the class quota is $tau_C = floor((1-R) dot |"train"|)$.
Each class retains $min(n_c, tau_C)$ frames. Classes below the quota are kept
in full; classes above it are reduced by a second water filling at the burst
level, where each burst receives a quota proportional to its length and the
frames are chosen by `spread_top`: the burst is divided into equally sized
blocks by original row index and the highest-confidence frame of each block is
kept. For `no_animals` the quota is divided 60/40 between Path A hard negatives
and Path B empty frames, so that the rescue path is not starved.

#figure(
  block(
    width: 100%,
    inset: (x: 6pt, y: 5pt),
    radius: 2pt,
    stroke: 0.5pt + luma(90),
  )[
    #set text(size: 7.2pt)
    #grid(
      columns: (1.9em, 1fr),
      column-gutter: 0.5em,
      align: (right, left),
      row-gutter: 1.2pt,
      [1], [*procedure* Curate(frames $F$, ratio $R = 0.40$)],
      [2], [*for* each frame $f in F$ *do*],
      [3], [#h(1em) *if* $f$ has an annotated box *then* route($f$) $->$ A],
      [4], [#h(1em) *else if* MDV6($f$, $tau = 0.15$) *then* route($f$) $->$ A],
      [5], [#h(1em) *else* route($f$) $->$ B],
      [6], [group frames into bursts (same class and resolution, IoU $>= 0.5$)],
      [7], [*for* each burst $b$ *do*],
      [8], [#h(1em) background($b$) $->$ NaN-aware mean of three masked representatives],
      [9], [#h(1em) $h(b) ->$ 64-bit DCT perceptual hash; cluster per resolution],
      [10], [assign whole camera clusters (complete linkage, Hamming $<= 0.10$) to validation],
      [11], [assign whole bursts to test; the remainder forms the train split],
      [12], [$tau_C -> floor((1 - R) dot |"train"|)$],
      [13], [*for* each class $c$ *do*],
      [14], [#h(1em) $k_c -> min(n_c, tau_C)$],
      [15], [#h(1em) *for* each burst $p$ in $c$ *do*],
      [16], [#h(2em) $q_p ->$ water_fill($|p|$, $k_c$); select $q_p$ frames by spread_top($p$)],
      [17], [drop rescued animal crops with $0.15 <= "conf" < 0.30$],
      [18], [*assert* leakage(train, test) $= 0$ and overlap(train, val) $= 0$],
    )
  ],
  caption: [
    Leakage-free curation. Steps 2–5 are P1; steps 6–11 build groups and assign
    splits before any frame is removed; steps 12–17 prune the train split only.
  ],
  kind: "algorithm",
  supplement: [Algorithm],
) <alg:curation>

The procedure returns 25,191 usable frames: 15,933 for training, 3,678 for
validation, and 5,580 for test, with zero burst leakage and zero camera overlap
between training and validation. Section 4.3.1 reports the audit.

#heading(numbering: none)[3.4 P3: Dual-path classification]

A single classifier serves both paths. The alternative, one classifier per path,
was rejected because the subset without boxes contains only five `lynx` and
sixteen `wolf` frames: a dedicated rescue model cannot learn those classes,
whereas a shared head lets Path B frames borrow species evidence that Path A
crops provide in quantity. The two backbones evaluated are ConvNeXt V2-Tiny
@convnextv2 and DINOv2-Base @dinov2, each with a linear eight-way head and a
$384 times 384$ input.

Because the residual imbalance after curation is still 30.5:1, training
minimises a logit-adjusted cross-entropy @menon:

$ cal(L)_"LA"(y, z) = -log frac(exp(z_y + tau log pi_y), sum_(c=1)^8 exp(z_c + tau log pi_c)) $

where $pi_c$ is the training frequency of class $c$ after pruning and
$tau in [0.5, 1.0]$ is selected on the location-disjoint validation split.
Frames are augmented on the fly; @tab:augmentation lists the transformations, which are
restricted to the train split.

#figure(
  t3(
    ([Transformation], [Prob.], [RGB (day)], [IR (night)]),
    (
      ([Horizontal flip], [0.50], [active], [active]),
      ([Brightness / contrast], [0.40], ([$plus.minus 0.15$]), ([$-0.05$ to $0.15$])),
      ([Motion blur], [0.20/0.10], ([kernel 3]), ([radius 2–3])),
      ([Sensor noise], [0.15], ([ISO 0.005–0.02]), ([$sigma$ 0.04–0.07])),
      ([Grayscale], [0.25], ([3-channel]), [no-op]),
      ([Coarse dropout], [0.20/0.10], ([1–2 holes]), [same]),
    ),
    align: (left, center, center, center),
    size: 7.5pt,
    widths: (1.45fr, 0.62fr, 0.87fr, 0.87fr),
  ),
  caption: [
    Training-time augmentation. Where two probabilities are given, the first
    applies to Path A and the second to Path B. Validation and test frames
    receive only normalisation and tensor conversion.
  ],
) <tab:augmentation>

A non-deep comparator is trained on the same inputs. A frozen backbone extracts
a 768-dimensional embedding, which is concatenated with nine tabular features
from P1 and the preprocessing stage: path indicator, maximum detection
confidence, number of detections, box area ratio, box aspect ratio, distance of
the box from the frame border, infrared flag, mean luminance, and Laplacian
sharpness. An XGBoost classifier @xgboost is fitted on the concatenation with
inverse-square-root class weights. Because the visual representation is not
fine-tuned, this model is a lower bound on what the same features can support,
and it isolates the contribution of representation learning from the
contribution of curation.

#heading(numbering: none)[3.5 P4: Calibration and burst aggregation]

Each path is calibrated independently with a temperature scalar fitted on the
validation split @guo:

$ tilde(z)_t = frac(z_t, T_"path"), quad p_t = "softmax"(tilde(z)_t) $

Two calibrated baselines are used. Uniform pooling averages the logits of a
burst; confidence-weighted pooling sets $w_t = max_c p_(t,c)$. Both are
single-signal rules and neither can distinguish a sharp frame from a blurred one
that happens to be confident.

The experiment replaces $w_t$ with a zero-order Sugeno inference system
@takagi over three continuous inputs, each partitioned into three linguistic
sets, giving 27 rules. The inputs are model confidence $u_1$ (calibrated margin
$p_((1)) - p_((2))$), visual reliability $u_2$ (a $0$–$100$ score combining
detection confidence, box area ratio, colour mode, and local sharpness and
contrast), and species rarity $u_3$ (inverse training frequency). Each continuous
input is partitioned by trapezoidal shoulders with breakpoints
$(0, 0.40, 0.45, 0.65, 0.70, 0.90, 1)$ for $u_1$ and $(0, 30, 35, 55, 60, 85,
100)$ for $u_2$, so that adjacent sets overlap and a frame near a boundary
contributes to both rules:

$ mu_"trap"(x, a, b, c, d) = max(min(frac(x-a, b-a), 1, frac(d-x, d-c)), 0) $

Overlap is deliberate. Visual reliability is a heuristic score, and a hard
threshold on it would turn a small change in sharpness into a different rule
with a different weight. Rule $r$ with antecedent sets $A_i, B_j, C_k$ fires
with strength

$ alpha_r = min(mu_(A_i)(u_1), mu_(B_j)(u_2), mu_(C_k)(u_3)) $

and the two consequents are obtained by weighted average. The consequents are
not tabulated constants but values of two monotone functions, so that the rule
base can be fitted rather than hand-tuned:

$ c_(i j k) = "clip"(15 + 32(2-i) + 12(2-j) + 14k, 10, 95) $

$ omega_(i j) = 0.04 + 0.30 i + 0.18 j $

Three rules show the intended behaviour. R25 (high confidence, good quality,
common species) produces the lowest triage score, 15, and the full frame weight.
R27 keeps the weight at 1.00 but raises the score to 43 because the species is
rare. R19 keeps a common species at a moderate score of 39 while cutting the
weight to 0.64 because the frame is poor. Rarity never touches the weight, and
quality never touches the score without also touching the weight.

Appendix A lists the resulting 27 rules.

The frame weight and the triage score are deliberately separated. The weight
$w_t$ depends on $u_1$ and $u_2$ only, while the triage score
$s_t = sum_r alpha_r c_r slash sum_r alpha_r$ depends on all three inputs. The
reason is asymmetric cost. If rarity increased the aggregation weight, a single
blurred frame misclassified as `wolf` could override an entire `deer` burst.
Rarity should instead raise the priority of human review, which is what the
triage score does. The operational zones are $s_t <= 35$ (auto-accept),
$35 < s_t <= 70$ (standard review), and $s_t > 70$ (critical review).

The burst decision is the weighted average of calibrated logits:

$ Z_"seq" = frac(sum_(t in S) w_t tilde(z)_t, sum_(t in S) w_t), quad hat(y)_"seq" = arg max_c Z_("seq",c) $

Because both paths produce logits in the same eight-dimensional space, a burst
that mixes Path A and Path B frames requires no reconciliation step.
