# How AI was used

**Tool:** Claude Code (Claude Opus 5.6), working from a long written prompt by Vimal and the RSKD brief.

**What it wrote:** substantially all of the code, tests, scripts, configuration and documents in this repository, including
the association logic. It also ran the experiments, chose parameter values from the tuning grids, and picked and traced the
three ID switches. Commits made during that work carry the author name "Claude" and a co-author line.

**What Vimal set:** the choice of improvement (a second pass over low-score detections), the tuning and test
sequences, the CPU-only ONNX approach, the three-service layout, the API and page contents, and the rule that no result may be
invented or tuned on the test sequences.

**Decisions made by the AI, worth questioning in review:**

- Time is measured in seconds, not frames, after a 10 FPS sample clip showed too many lost IDs.
- `confirm_hits` is 2, although 1 scored slightly higher in tuning.
- Lost targets are left out of the second pass.
- YOLOX-tiny was chosen over YOLOX-nano. The app's score limits were checked by eye, not scored.

**How it was checked:** 32 automated tests; TrackEval on a made-up sequence with a known answer before it was used on real data;
the switch counter gives the same counts as TrackEval on both test sequences; the page was driven in a real browser; the
annotated videos and evidence images were looked at. See [FINAL_AUDIT.md](../FINAL_AUDIT.md).

**Other people's work:** listed under Credits in the [README](../README.md#credits). No existing tracker was copied or wrapped.
