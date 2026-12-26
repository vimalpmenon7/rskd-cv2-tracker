# Recording checklist

**Before recording**

- [ ] Docker is running, and `docker compose up --build` has worked once on this laptop. Later builds are then fast.
- [ ] `docker compose down` in the old folder, so port 8080 is free.
- [ ] The repository is pushed, so that you can clone it on screen.
- [ ] Editor open with: `web/app.js`, `gateway/nginx.conf`, `service/main.py`, `service/jobs.py`, `service/video.py`, `tracker/tracker.py`, `tracker/association.py`, `tracker/kalman_filter.py`.
- [ ] `README.md` results table and `docs/id_switch_analysis.md` open with images showing.
- [ ] Notifications off. The email with your form link is closed. Microphone tested.

**Commands, in order**

```bash
git clone https://github.com/YOUR_USERNAME/rskd-cv2-tracker.git demo
cd demo
docker compose up --build
```

Then open <http://localhost:8080>. In a second terminal, for the API part:

```bash
curl http://localhost:8080/health
curl -F file=@samples/not_a_video.mp4 http://localhost:8080/track
```

**On the page**

1. Click the sample "moving camera". Point at the progress bar, the video and the table.
2. Choose `samples/too_long.mp4`. Read out the message.
3. Choose `samples/not_a_video.mp4` and press Track video. Read out the message.

**After recording**

- [ ] The length is between 5 and 8 minutes, and your voice is clear.
- [ ] All five points are covered: start it, use it, how it works, what you did, what still fails.
- [ ] Uploaded as **unlisted** on YouTube, and the link opens in a private browser window.
- [ ] `docker compose down`
