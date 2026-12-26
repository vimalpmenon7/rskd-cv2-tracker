# Final audit

Checked on 26 December 2026 on a Linux cloud machine (4 cores, 16 GB, no GPU). "Fresh clone" means a new `git clone` in an empty folder.

| Requirement | Status | How it was checked | Where |
|---|---|---|---|
| One command starts gateway, service and page | PASS, with a caveat | Built with `--no-cache` from a fresh clone and used. The caveat is below | `docker-compose.yml` |
| Upload, progress, video with IDs, track table | PASS | Driven in Chromium: progress shown, H.264 video played, table filled | `web/`, `service/` |
| `POST /track`, `GET /track/{id}`, `GET /health` | PASS | curl through the gateway, plus API tests | `service/main.py` |
| Clear message for bad input | PASS | Too long, not a video, wrong type, over 200 MB, empty, unknown job | `tests/test_api.py` |
| Samples that may be shared | PASS, one point to know | Cut from OpenCV's public sample video, whose own licence is not stated separately | `samples/` |
| Own association logic; lost and missed targets handled | PASS | 19 tracker tests | `tracker/` |
| Split committed before tuning | PASS | First commit, before any tracker code | `docs/sequence_split.md` |
| Tuning never used test sequences | PASS | `tune.py` loads only the tuning pair; settings unchanged after the test run | `docs/tuning.md` |
| HOTA, IDF1, MOTA, ID switches from TrackEval | PASS | Same table again from a fresh clone; known-answer test also passes | `results/test/` |
| One improvement, reported fairly | PASS | IDF1 and HOTA fell on both test sequences, and the README says so | `README.md` |
| Three ID switches with frames | PASS | Switch counts equal TrackEval's (30 and 54); images inspected | `docs/id_switch_analysis.md` |
| Five scaling answers, 200 words at most | PASS | Counted: 189 to 196 words | `docs/scaling_answers.md` |
| Automated tests | PASS | 32 passed (30 and 2 skipped without TrackEval) | `tests/` |
| AI use disclosed | PASS | | `docs/AI_USAGE.md` |
| README about one page | PARTLY | Complete, but longer than one printed page | `README.md` |
| Tried on an ordinary 8 GB laptop | NOT COMPLETED | The service used about 300 MB while tracking and is capped at 3 GB, but no laptop was used | |
| Repository on GitHub, then public | NOT COMPLETED | Needs Vimal's account | `docs/publish_repository.md` |
| Walkthrough video | NOT COMPLETED | Needs Vimal's voice | `docs/video_walkthrough_script.md` |
| Form submitted | NOT COMPLETED | Needs Vimal | `SUBMISSION_PACKET.md` |

**Docker caveat.** The test machine reaches the internet only through a proxy, so the build there used an extra settings file, outside this
repository, that adds the proxy and its certificate. The plain command has not been run on a normal connection yet.
Run it once on your laptop before recording.

## Strengths

- Works end to end, and the scores reproduce exactly from a fresh clone.
- A negative result is reported and traced to a specific box in a specific frame.
- Elapsed time is handled in seconds, which the uneven-frames question asks about.

## Weaknesses a reviewer may raise

- The improvement does not help identity, and with a moving camera, IDs rarely survive a gap of over half a second.
  Camera-motion correction would have fitted this task better.
- The uploaded-video path uses another detector and other settings, and was never scored.
- Only two tuning sequences, so small differences between settings mean little.
- All commits date from one day, under the author name "Claude".
