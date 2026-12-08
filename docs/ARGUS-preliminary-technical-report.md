# ARGUS: Local Retrieval of Unattended-Item Alerts With Adaptive Multi-Camera Inference

*Preliminary technical report · Evaluation snapshot of 7 December 2026*

**Abstract—** An unattended-item search system must first detect the event, then preserve enough visual evidence for an operator to retrieve it. ARGUS combines object detection, per-camera tracking and owner-separation logic with local image captioning and text-based search. An adaptive scheduler adjusts the interval between analyzed frames using measured processing time and limits batch size when captions accumulate. On nine labeled segments totaling 4.199 minutes, ARGUS detected one of four abandonment events and raised no alerts on five negative segments. Two missed events produced no bag tracks, and a third produced a track too brief to accumulate an unattended interval. In a separate gallery of 13 real crops, a relevant record appeared among the first three results for eight of ten queries. Cross-camera grouping recovered one of three labeled proxy pairs and introduced two incorrect pairs. On a three-stream CPU replay repeated in five blocks, adaptive sampling reduced mean processing time from 40.54 to 16.36 seconds by analyzing 63 of 183 frames. No scheduling condition emitted an alert on that replay, so the experiment measures processing cost without establishing event sensitivity under adaptation. These findings identify track acquisition and crop quality as priorities for deployment validation.

**Index Terms—** unattended-item detection, multi-object tracking, semantic retrieval, adaptive video analytics, edge computing.

## I. Introduction

A stationary bag may still be attended. A passerby can briefly stand closer to a bag than its owner, and a detector can lose the bag when it is set down. An operational alert therefore depends on a sequence of observations: the item is visible, a person can be associated with it, the owner departs, and the item persists. A missed track prevents all downstream stages from contributing. Conversely, a correct alert can be hard to find later if its crop contains too little context to describe the object.

ARGUS addresses three parts of this problem. First, it maintains an ownership history within each camera and records evidence when a separation persists. Second, it lets an operator search local captions and inspect the underlying crops from several cameras. Third, it regulates detector work on a shared processor. A fixed batch cap gives cameras regular turns, but a static cap alone cannot respond to longer inference steps or a growing queue of crops awaiting review. We evaluate the three functions using separate units of analysis: labeled video segments, queries and pairs of gallery records, and repeated runs on one host.

## II. Related Work

Multi-camera left-luggage work at the Performance Evaluation in Tracking and Surveillance workshop (PETS) treats luggage, its carrier and the recording viewpoints as related observations [1]. This sets a stricter standard for cross-view evaluation than assigning separate camera identifiers to local video extracts. ByteTrack associates lower-confidence detections with existing tracks, which can bridge weak observations during occlusion [2]. That benefit depends on acquiring a track in the first place, a distinction that matters for the low-resolution failures below.

VideoCLIP learns joint video–text representations for tasks including text-based video retrieval [3]. ARGUS uses a different retrieval unit: a caption of an alert crop. The intermediate text is inspectable, but a captioning error becomes part of the searchable record. Chameleon adapts video analytics configurations to trade resource use against accuracy [4]. ARGUS uses runtime step latency and pending caption count as feedback. Its controller has no online estimate of lost event recall.

## III. System Architecture and Adaptive Load Balancing

**Detection and ownership.** A shared YOLOv8m detector processes due frames in batches. Each camera has its own ByteTrack instance, track-ID counter through `_IsolatedSTrack`, `AutoFindFSM` and set of published alerts. Detections are mapped back to source-image coordinates. The current code selects person class 0 and COCO item classes 24, 26 and 28 (backpack, handbag and suitcase). The archived evaluation instead records [24, 26, 27], which included tie (27). Neither configuration selects umbrella (25). Current ByteTrack defaults set both the high-confidence association and new-track thresholds to 0.42 and the base track buffer to 45. The archived failure analysis used a new-track threshold of 0.60. The current implementation also includes stationary-item recovery and region-of-interest checks. The archived results do not measure the effects of these changes.

An unverified bag acquires an owner from nearby tracked people. Once associated, it enters **IN_TRANSIT**. Separation from that owner initiates **WARNING**, and a timely return resets the timer. A sustained warning produces **ABANDONED**. Briefly missing items keep their state until the missing-frame allowance expires. A nearby new bag ID can inherit the record of an absent track. Proximity in image pixels is a heuristic for ownership, particularly in crowded or perspective-distorted views.

**Evidence and search.** After successful crop writes, the producer atomically publishes metadata marked `pending_vlm_review`. A local Ollama worker captions the item with Moondream and marks it `vlm_completed`. The current prompt also asks about the surface immediately around the item. The indexer encodes the caption with `all-MiniLM-L6-v2`, upserts it into a cosine-distance ChromaDB collection and marks the file `INDEXED`. The dashboard embeds a text query with the same encoder and displays ranked records and their crops. Cross-camera grouping requires distinct camera IDs and pairwise agreement on time and caption similarity throughout each group. When both captions are available, the current correlator screens for incompatible object types, colors and poses, then combines embedding similarity, attribute similarity and temporal proximity. The archived pair scores should not be attributed to these changes. It uses footage-relative seconds when available for both records and otherwise compares wall-clock timestamps. Resolution status is an operator action on the indexed records.

**Static and adaptive scheduling.** Stage 1 advances skipped source frames with a capture grab. When several cameras are due, a round-robin cursor selects up to the batch cap. A deferred file stream retains its due frame, and another stream can continue after its neighbor reaches end of file. Target tick rate, minimum tick duration and requested idle fraction determine optional sleep on inference-bearing ticks. This makes detector batch size and wall-clock processing rate independently configurable.

Stage 2 measures elapsed work on active inference steps. It compares both an exponential moving average and a short-window mean with thresholds derived from the tick budget after reserving headroom. Sustained overload increases the shared stride by one, up to its ceiling. Sustained underload reduces it toward the configured base. Separate thresholds and consecutive-window requirements limit oscillation. Each active camera recalculates its effective sampling rate as source frame rate divided by stride. `update_effective_fps` rescales the abandonment threshold, occlusion allowance and in-progress counters, preserving elapsed warning time approximately under rounding. Rescaling cannot recover an owner departure or return that occurred entirely between samples.

The controller also counts pending VLM records periodically and following alert publication. Above the backlog threshold it halves the effective batch cap, with a floor of one. At or below the threshold it restores the base cap. This mechanism regulates new detector work while the separate caption worker drains its queue.

## IV. Experimental Methodology and Results

**Setup and evidence.** The saved environment reports a 12th-generation Intel Core i7-1260P with 12 physical cores, 16 logical processors and 15.63 GiB RAM, running Windows 11 and Python 3.14.3 with CUDA unavailable. It records PyTorch 2.14.0+cpu, Ultralytics 8.4.160, OpenCV 5.0.0, ChromaDB 1.5.9, SentenceTransformers 6.3.0 and SciPy 1.17.1. The local detector weights match the recorded SHA-256 digest. We recomputed results from the saved rows. The current driver implements real-crop retrieval and heterogeneous replay, but the exact source revision and invocation behind the archived metrics have not been established. This is an artifact audit, not an independent rerun.

### A. Real-footage event detection (Exp. 1)

The manifest defines nine segments from four named files, with a combined duration of 251.94 s. It specifies image size 640, a five-second abandonment interval, stride 5 for the approximately 30-frame/s clips and stride 3 for the 15-frame/s courtyard clip. A first alert within the reference event window counts as a true positive. Additional or out-of-window alerts count as false positives. A negative segment with no alert counts as one true negative. Delay is measured in footage seconds from window onset.

**TABLE I. Real event outcomes and evidence for the misses**

| Source and resolution | Positive / negative segments | TP / FP / FN / TN | Evidence |
|---|---:|---:|---|
| sample2.mp4, 640 × 480 | 0 / 2 | 0 / 0 / 0 / 2 | Neither passersby nor short attended dwell triggered an alert. |
| video1.mp4, 640 × 480 | 1 / 1 | 1 / 0 / 0 / 1 | Alert at 53.053 s for an event window starting at 46.5 s. |
| test_backpack.mp4, 720 × 480 | 1 / 1 | 0 / 0 / 1 / 1 | On the positive segment, 31 frames had raw bag detections, three had a tracked bag, and the warning counter reached 0 of 30 required frames. |
| test_abandoned_bag.mp4, 320 × 240 | 2 / 1 | 0 / 0 / 2 / 1 | The two positive segments had 28 and 51 raw bag frames. Maximum confidence was 0.4902 and 0.4844, respectively. Neither produced a tracked bag. |
| **Total** | **4 / 5** | **1 / 0 / 3 / 5** | **6 of 9 segments correctly classified.** |

Event precision was 1/1, recall 1/4 and F1 0.400. Segment accuracy was 6/9 (66.7%). The observed false-positive proportion was 0/5 negative segments, and the false-alarm rate was 0 over 4.199 video-minutes. Only one detection contributed a delay, 6.5531 s. These denominators matter: one alert supports the precision estimate, and the delay distribution cannot be estimated from one observation.

The courtyard peaks fell below the archived run’s 0.60 new-track threshold. Both exceeded the current 0.42 default, but the saved runs cannot establish whether either event would now be detected. In contrast, the sidewalk peak reached 0.6182, and one bag ID did appear. Its very short track supports a track-continuity failure. The artifact’s label “track fragmentation” does not establish repeated ID switches or isolate which association failed. A detector threshold change alone cannot be assumed to resolve all three misses.

### B. Local caption retrieval and proxy correlation (Exp. 2)

The gallery contains 13 captioned crops. All 13 saved caption strings match their indexed documents and metadata. Only one record is explicitly identified as the tight Phase 1 alert crop. Search results measure retrieval **conditional on gallery inclusion**, so they cannot be multiplied by segment recall to obtain end-to-end performance. Ten queries cover objects including backpacks, a table, an umbrella and a small courtyard bag.

**TABLE II. Retrieval by query and correlation by unordered record pair**

| Measure | Result | Interpretation |
|---|---:|---|
| Macro Recall@1 / Recall@3 | 0.3650 / 0.5533 | Mean fraction of each query’s relevant records returned within the cutoff. |
| Hit@1 / Hit@3 | 6/10 / 8/10 | Queries with at least one relevant result within the cutoff. |
| Mean reciprocal rank | 0.7250 | Mean reciprocal position of the first relevant result. |
| Pair TP / FP / FN / TN | 1 / 2 / 2 / 61 | 66 evaluated pairs, three labeled matches and three proposed matches. |
| Pair precision / recall / F1 | 1/3 / 1/3 / 1/3 | One proposed pair recovered a labeled match. |

At a 15 s time window and cosine similarity threshold of 0.65, grouping recovered the hallway MP4/AVI pair but also linked each member to the `sample2` crop. It missed the sidewalk and courtyard pairs. These are proxy comparisons across encodings, clips or time points. The manifest reports zero PETS 2006 image-sequence directories in the search scope. The experiment supplies no synchronized dual-angle PETS result.

The tight hallway alert crop was captioned as a shoe. Other hallway crops yielded backpack descriptions, while one small courtyard crop yielded “urn.” The sidewalk small-bag query first retrieved a relevant record at rank four. These examples show where operator inspection adds value. They do not quantify a controlled benefit from padding or a general caption-accuracy rate.

### C. Three-stream scheduling ablation (Exp. 3)

The artifacts identify `sample2.mp4`, `video1.mp4` and `test_backpack.mp4`. The raw case ID specifies frames 1080–1141, consistent with 61 frames per stream and 183 aggregate reads. Each of five blocks contains all three conditions in cyclic order: baseline/static/adaptive, static/adaptive/baseline, adaptive/baseline/static, then the first two orders again. Blocking permits within-repetition comparisons. The rotation is only partially balanced over five blocks.

The driver defines the baseline as uncapped and unpaced, Stage 1 with a cap of two, and Stage 2 with a base stride of one and ceiling of six. Both scheduled arms request five ticks/s and 20% headroom. These are driver settings consistent with the exported telemetry, subject to the provenance limitation below. The Stage 2 condition also changes batch composition: mean batch sizes in the raw runs were 3.00, 1.99 and 3.00, respectively. Hence a difference between stages measures the joint scheduling configuration.

**TABLE III. Run-level systems measurements, mean ± sample SD over five blocks**

| Condition | Wall time (s) | Aggregate read frames/s | Aggregate inferred frames/s | Mean active step (ms) | Run p95 step (ms) | Inferred / read per run |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 40.54 ± 1.54 | 4.52 ± 0.17 | 4.52 ± 0.17 | 663.3 ± 25.2 | 762.1 ± 81.5 | 183 / 183 |
| Stage 1 | 43.62 ± 1.02 | 4.20 ± 0.10 | 4.20 ± 0.10 | 378.3 ± 8.8 | 453.6 ± 29.4 | 183 / 183 |
| Stage 2 | 16.36 ± 0.74 | 11.20 ± 0.51 | 3.86 ± 0.17 | 619.5 ± 27.9 | 731.0 ± 119.7 | 63 / 183 |

The percentile column averages each run’s 95th percentile. Step work is measured on inference-bearing ticks before deliberate pacing sleep. Stage 1 shortened the active step but took longer to finish the replay. Stage 2 reduced mean wall time by 59.63% versus baseline while sending 65.57% fewer frames to inference. Aggregate **read** throughput rose while **inference** throughput fell. Each adaptive run recorded five stride changes, reached stride six and recorded zero batch-cap changes. The two scheduled arms reported 20% idle headroom and the baseline 0%. This is scheduler sleep accounting, not measured CPU utilization or power. All 15 runs emitted zero alerts, so identical alert counts do not show preserved event recall.

**TABLE IV. Selected paired contrasts. Difference = second condition minus first. Intervals are nominal 95% paired-t intervals.**

| Contrast and metric | Mean difference [95% CI] | t(4) | Two-sided t p | Paired Cohen’s d_z | Exact two-sided signed-rank p |
|---|---:|---:|---:|---:|---:|
| Baseline → Stage 1, wall s | +3.080 [2.105, 4.055] | 8.77 | 0.000931 | 3.92 | 0.0625 |
| Baseline → Stage 2, wall s | −24.172 [−25.981, −22.363] | −37.09 | 0.000003 | −16.59 | 0.0625 |
| Stage 1 → Stage 2, wall s | −27.252 [−28.619, −25.885] | −55.36 | 0.000001 | −24.76 | 0.0625 |
| Baseline → Stage 2, read frames/s | +6.680 [6.089, 7.271] | 31.36 | 0.000006 | 14.03 | 0.0625 |
| Baseline → Stage 2, inferred frames/s | −0.664 [−0.904, −0.424] | −7.69 | 0.001538 | −3.44 | 0.0625 |
| Baseline → Stage 2, mean step ms | −43.76 [−81.57, −5.96] | −3.21 | 0.032463 | −1.44 | 0.1250 |
| Baseline → Stage 2, p95 step ms | −31.13 [−168.51, 106.25] | −0.63 | 0.563420 | −0.28 | 0.4375 |

For each metric we aligned runs by replication and computed the five differences. The paired effect size divides their mean by their sample SD. Its large magnitude for wall time reflects consistent differences on repeated playback of the same workload. At five nonzero pairs there are only 32 equiprobable sign assignments under the signed-rank null. Even when all differences agree in sign, the smallest exact two-sided p-value is 2/32 = 0.0625. Thus none of these signed-rank comparisons crosses 0.05. The smaller t-test p-values rely on a different model for the paired differences. With five blocks, its distributional assumptions are difficult to assess. The reported tests are exploratory and unadjusted for multiple comparisons. Constant paired differences are best reported in their original units because standardization by their zero sample SD is undefined.

### D. Controlled logic verification (Exp. 0)

**TABLE V. Controlled probes, excluded from real-footage metrics**

| Test family | Result | What the checks establish |
|---|---:|---|
| Positive event scripts | 3/3 passed | Clean departure, passerby interference and brief occlusion with ID merge each produced an alert. |
| Negative event scripts | 4/4 passed | Attended dwell, owner return, an unowned item and transient noise produced no alerts. |
| Tracker isolation | Passed | Three camera-local counters each began at IDs 1 and 2. Resetting another camera preserved the first camera’s sequence. |
| Seeded queue pressure | Passed | Three cameras produced three alerts; four stride and two batch-cap transitions were recorded during throttle and restore. |

The nine checks provide evidence about state transitions and scheduling under constructed inputs. In particular, the queue probe exercises behavior absent from the real scheduling runs.

## V. Deployment Cost, Hardware Adaptation and Multi-Node Scaling

Local Moondream inference incurs zero cloud VLM API charges on this path. A deployment still incurs capital expenditure for cameras, compute, storage and networking, and operating expenditure for electricity, maintenance and operator review. A site can calculate electricity cost as measured average input power in kW × operating hours × local tariff per kWh. The artifacts contain none of these cost inputs. They support a billing distinction, not a measured total cost or savings percentage.

On the evaluated CPU, a larger stride let the system traverse recorded footage faster, at the cost of fewer observations per camera. Commissioning should measure how frequently a small bag or returning owner is sampled alongside processing time and caption backlog. A GPU installation could test larger batches, a smaller stride or higher image resolution, then set budgets from measurements on positive event windows. The CPU experiment does not determine GPU settings or maximum sustainable live camera count.

For a multi-floor installation, a proposed design would pin each camera’s tracker and FSM to a single worker, shard cameras across GPUs or nodes, and forward durable, uniquely identified events to a shared search service. Local absolute crop paths would need shared storage identifiers. Grouping across floors would also need clock alignment and physically plausible transition times. Cross-host idempotency and resolution updates would require shared coordination. The measurements here cover one node only.

## VI. Threats to Validity, Limitations and Future Work

**Internal validity.** Replications reuse footage and hardware. A cyclic order reduces some ordering effects, but five blocks do not fully balance position, warm-up or thermal drift. The experiment changes pacing, batch size and sampling density together. A factorial follow-up should hold the other settings fixed while varying each control and should retain per-step timings, queue traces and run arguments.

**External validity.** Nine segments from four files and a small, assembled retrieval gallery give limited scene diversity. Container variants can share scene content. A CPU-only finite replay provides no estimate of sustained end-to-end capacity on live feeds, and the proxy pairs provide no independent-view re-identification benchmark. Evaluation on held-out cameras and synchronized multi-view luggage sequences should include longer negative exposure and genuine cross-camera travel.

**Construct validity.** The event labels operationalize separation from an inferred owner. Pixel proximity depends on viewpoint, and a track can disappear before the timer starts. Relative footage seconds are comparable only if clips share an origin or have calibrated offsets. A high query rank measures relevance among indexed captions and excludes everything the detector missed. A correct caption can still describe the wrong crop. Future testing should independently annotate event onset and object boxes, verify class IDs, and measure track initiation, duration, ID switches and recall by object size. A paired crop study should hold the object, frame, prompt and model fixed while varying context. The adaptive arms should then be compared on the same positive windows for missed events, alert delay, retrieval quality, power and queue latency.

## VII. Conclusion

ARGUS detected one of four real abandonment events and correctly left all five negative segments unalerted. Two missed courtyard events never acquired tracks, while the sidewalk event had too few tracked observations to support the warning interval. Local search retrieved a relevant crop within three results for eight of ten queries, but grouping recovered only one of three proxy pairs. Adaptive sampling cut CPU replay time substantially by reducing detector calls. The priority for a deployment study is to measure that trade-off on footage containing verified events, with synchronized camera views and sufficient exposure to estimate false alarms.

## References

[1] J. Martínez-del-Rincón *et al.*, “Automatic Left Luggage Detection and Tracking Using Multi-Camera UKF,” PETS Workshop, 2006. [Institutional publication record](https://pure.qub.ac.uk/en/publications/automatic-left-luggage-detection-and-tracking-using-multi-camera-/).

[2] Y. Zhang *et al.*, “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” ECCV, 2022. [Paper](https://arxiv.org/abs/2110.06864).

[3] H. Xu *et al.*, “VideoCLIP: Contrastive Pre-training for Zero-shot Video-Text Understanding,” 2021. [Paper](https://arxiv.org/abs/2109.14084).

[4] J. Jiang *et al.*, “Chameleon: Scalable Adaptation of Video Analytics,” ACM SIGCOMM, 2018. [Publisher record](https://doi.org/10.1145/3230543.3230574).

## Audit Notes for the Authors

- **Evaluation revision.** The current `project/run_ieee_evaluation.py` uses the archived attended-sample window (frames 1050–1824), extracts real crops for captioning, runs heterogeneous replay and writes the real-footage artifact names. Its correlation code explicitly excludes the tight Phase 1 crop. The archived exports do not carry a Git revision or full run arguments. Confirm those before claiming exact reproducibility, and rerun against the current detector, tracker and caption/grouping code before attributing the results to this checkpoint. The 320-pixel Exp. 3 image size is a driver default rather than a verified invocation.
- **Detection denominators and labels.** `project/eval_results/exp1_real_detection.csv` includes an aggregate row that must be excluded when summing cases. The standalone manifest matches the JSON’s embedded manifest. The Markdown heading “Aggregate Real-Footage Accuracy” lists precision, recall and F1 but does not explicitly report segment accuracy. `sd_detect_delay_sec=0.0` with `n_detected_delays=1` is a reporting convention. No independent annotation protocol, inter-rater agreement or false-alarm confidence bound was supplied. The Markdown’s blanket subthreshold explanation conflicts with the sidewalk row’s 0.6182 maximum and three tracked frames.
- **Caption provenance and quality.** The 13 stored `semantic_caption` values in `project/eval_results/real_runs/exp2_real/alerts/` match the corresponding Chroma documents. The CSV describes caption-stage status as `vlm_completed`; the final files are `INDEXED`. These are compatible lifecycle snapshots. The saved tight-crop JPEG is **50 × 54 pixels**, while `project/eval_results/report_ready_results.md` describes a 40 × 40 crop. Its example caption mentioning pink accents is not the listed hallway MP4 caption. There is no matched padding ablation, per-caption correctness score, immutable Moondream model digest or saved request/response log establishing how each caption was produced.
- **Pair population.** `project/eval_results/exp2_real_retrieval_correlation.csv` supplies aggregate pair metrics. The JSON’s `correlation_result` gives the true and predicted pairs and 61 TN. Thirteen gallery items admit 78 unordered pairs, whereas 66 corresponds to 12 items. The group count is also consistent with 12 members (one triple and nine singletons). The current driver excludes the tight Phase 1 crop explicitly. The archived data establish the denominator, while the exact producing revision remains unverified. Report 66 evaluated pairs. The ten queries have per-query relevance counts and first-relevant ranks, but the saved metrics do not provide full rankings and independent relevance judgments for every query–item pair.
- **Statistical reconstruction.** For `project/eval_results/exp3_real_ablation.csv`, the condition means and nonconstant paired contrasts reconcile to the displayed precision with `raw_runs.csv` and `statistical_summary.json`. Pair by `replication`, not CSV row position. Printed rates and wall times are already rounded. The JSON/CSV use infinity and zero p-values for constant nonzero differences, and sentinel values for all-zero differences. These are degenerate cases. No per-frame ground truth, underlying step-latency samples, joint throughput/accuracy curve or measured energy accompanies this ablation.
- **Controlled and operational records.** `project/eval_results/exp0_controlled_verification.csv` and JSON contain nine checks. `raw_runs.csv` has seven Exp. 0 rows covering the scripted scenes; the two probes are documented separately. The JSON reports protected-directory snapshots as unchanged. The audit did not reproduce those before/after snapshots or regenerate footage, captions or timings. Duplicate file hash prefixes in the discovery inventory also preclude interpreting every listed path as an independent recording.
