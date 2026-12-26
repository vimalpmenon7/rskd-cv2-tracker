# Walkthrough script, about 7 minutes

Say it in your own words. Change anything that is not true for you, above all in part 4. If you cannot explain a line on
screen, read that file again before recording.

## 0:00 Start it

*Terminal in an empty folder. Clone, `cd`, `docker compose up --build`.*

> Hi, I'm Vimal, and this is my submission for task CV-2, Keep the ID. This is a fresh clone. One command starts everything:
> a gateway, the tracking service and the web page. While it builds: the detector's weights are downloaded and
> checked during the build, so the running service doesn't need the internet.

*Cut or pause during a slow build, and say so. Open localhost:8080 and point at "Service ready".*

## 0:50 Use it

*Click the sample "moving camera".*

> This clip sways like a camera on a small boat. The upload returns a job ID straight away, and the page asks for progress
> twice a second, so it never freezes. Each person has a box and an ID, and the table shows when each ID was first
> and last seen. Clicking an ID jumps to that moment.

*Choose `too_long.mp4`, then `not_a_video.mp4`.*

> Now bad input. This clip is 25 seconds, and the page says the limit is 20. This one is a text file renamed to mp4. It gets
> past the file name check, but the server tries to decode it and says it can't be read as a video.

## 2:00 How it works

*`web/app.js`, `upload` and `waitForResult`.*

> I'll follow one request. The page posts the file to slash track.

*`gateway/nginx.conf`.*

> The gateway is the only public address. Track and health go to the API, everything else goes to the page.

*`service/main.py`, `start_tracking`; then `service/jobs.py`.*

> The API checks the type, size and length, then puts the clip in a queue and answers with the job ID. One worker takes one
> clip at a time, because the detector already uses every core.

*`service/video.py`, the loop in `track_clip`.*

> For every frame: detect people, update the tracker, draw, and write the frame to the video.

*`tracker/tracker.py`, `update`.*

> This is the main part. First, every track predicts where it should be now, using a Kalman filter with constant velocity.

*`tracker/association.py`, `cost_matrix` and `solve`.*

> Then I build a table of costs: one minus the overlap between each predicted box and each detection. Pairs that barely overlap, or that
> the filter finds implausible, are forbidden. The Hungarian algorithm picks the best one-to-one matches in total, not
> just the best pair first.

*Back to `tracker.py`, passes 2 and 3, then the diagram at the top of `track.py`.*

> Matched tracks correct their prediction. Unmatched ones become lost, not deleted. They keep their ID for three seconds, then expire.
> A new track needs two matches in a row before its ID is shown.

## 4:10 What I did

*README, results table.*

> I fixed the split first: tune on 02 and 05, test on 04 and 11. That is the first commit, before any tracker code.
> IDF1 matters most here, because it measures how much of the time a person has one correct ID.
>
> My improvement was a second pass over low-score detections. It helped on the tuning videos, but on the test videos IDF1
> dropped: 64.6 to 63.4 with the still camera, and 59.4 to 58.8 with the moving one. MOTA went up slightly, and there
> were one or two fewer switches. So it found a few more boxes but didn't keep identities better. I didn't retune
> after seeing that.
>
> On AI: Claude Code wrote most of this code from my instructions. I chose the improvement and the sequences. It was checked with
> 32 automated tests, with TrackEval on a small case where the right answer is known, and with a separate count of ID
> switches that matches TrackEval exactly.

*Add one sentence on what you checked or changed yourself. Only say it if you did it.*

## 5:30 What still fails

*`docs/id_switch_analysis.md`, one image at a time.*

> Three real switches. First, the improvement caused this one: a weak box with a score of 0.09 gave the filter a wrong speed,
> so the prediction slid away from a person standing still.
>
> Second, the camera jerks by 14 pixels, and an old lost track happens to fit better than the right one.
>
> Third, this person is hidden for 0.6 seconds while the camera changes direction. The prediction keeps going left, and
> another track takes over.
>
> After a gap of one to two seconds, the still camera kept the ID 12 times out of 21. The moving camera: 0 out of 6. So
> next I would estimate the camera's motion between frames and correct the predictions, then compare appearance.
> Also, the uploaded-video path uses a different detector, and I haven't scored that one.
>
> Thanks for watching.
