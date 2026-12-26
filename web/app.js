// Upload a clip, poll the job until it finishes, then show the video and the track list.
const $ = (id) => document.getElementById(id);
const MAX_SECONDS = 20.5; // same small tolerance as the server
const TYPES = [".mp4", ".webm", ".avi", ".mov", ".mkv"];
let chosen = null;
let busy = false;

function showError(text) {
  $("error").textContent = text;
  $("error").hidden = !text;
}

function setBusy(on) {
  busy = on;
  $("working").hidden = !on;
  $("submit").disabled = on || !chosen;
  document.querySelectorAll("[data-sample]").forEach((b) => (b.disabled = on));
}

function setProgress(percent, text) {
  $("bar").value = percent;
  $("message").textContent = text;
}

// The browser can read the length of most clips, which saves a pointless upload.
// Formats it cannot open resolve to null, and the server decides.
function readDuration(file) {
  return new Promise((resolve) => {
    const video = document.createElement("video");
    const finish = (value) => { URL.revokeObjectURL(video.src); resolve(value); };
    video.onloadedmetadata = () => finish(Number.isFinite(video.duration) ? video.duration : null);
    video.onerror = () => finish(null);
    video.src = URL.createObjectURL(file);
  });
}

async function choose(file) {
  if (busy) return;
  showError("");
  chosen = null;
  $("submit").disabled = true;
  $("file-name").textContent = file.name;
  if (!TYPES.some((t) => file.name.toLowerCase().endsWith(t))) {
    return showError(`"${file.name}" is not a supported video. Use ${TYPES.join(", ")}.`);
  }
  const seconds = await readDuration(file);
  if (seconds > MAX_SECONDS) {
    return showError(`This clip is ${seconds.toFixed(1)} seconds long. The limit is 20 seconds.`);
  }
  chosen = file;
  $("submit").disabled = false;
}

// XMLHttpRequest, because fetch cannot report upload progress.
function upload(file) {
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/track");
    request.upload.onprogress = (e) => {
      const percent = Math.round((100 * e.loaded) / e.total);
      setProgress(percent, percent < 100 ? `Uploading: ${percent}%` : "Checking the clip…");
    };
    request.onerror = () => reject(new Error("The service cannot be reached. Is it running?"));
    request.onload = () => {
      let body = {};
      try { body = JSON.parse(request.responseText); } catch { /* not JSON, handled below */ }
      if (request.status === 202) return resolve(body.job_id);
      const detail = typeof body.detail === "string" ? body.detail : `The upload failed (error ${request.status}).`;
      reject(new Error(detail));
    };
    const form = new FormData();
    form.append("file", file);
    request.send(form);
  });
}

async function waitForResult(jobId) {
  let misses = 0;
  for (;;) {
    await new Promise((r) => setTimeout(r, 500));
    let response;
    try {
      response = await fetch(`/track/${jobId}`);
      if (response.status >= 500) throw new Error();
      misses = 0;
    } catch {
      if (++misses >= 10) throw new Error("Lost contact with the service while tracking.");
      continue;
    }
    const job = await response.json();
    if (!response.ok) throw new Error(job.detail);
    if (job.status === "failed") throw new Error(job.error);
    if (job.status === "done") return job;
    if (job.status === "queued") setProgress(0, "Waiting for another clip to finish…");
    else setProgress(job.progress, `Tracking: frame ${job.frames_done} of ${job.total_frames} (${job.progress}%)`);
  }
}

// Same hue formula as colour() in service/video.py. OpenCV hue runs 0-179, CSS 0-359.
// HSV(h, 200/255, 1) equals HSL(h, 100%, 60.8%).
const colour = (id) => `hsl(${((id * 47) % 180) * 2} 100% 60.8%)`;

function showResult(job) {
  $("video").src = job.video_url;
  $("download").href = job.video_url;
  $("download").download = "tracked.mp4";
  $("facts").textContent = `${job.frames_processed} frames tracked in ${job.processing_seconds.toFixed(1)} s.`;
  const n = job.tracks.length;
  $("count").textContent = n === 0 ? "No people were found" : `${n} ${n === 1 ? "ID" : "IDs"} found`;
  $("hint").hidden = n === 0;
  $("rows").replaceChildren(...job.tracks.map((t) => {
    const row = document.createElement("tr");
    const jump = document.createElement("button");
    jump.className = "link";
    jump.textContent = `ID ${t.id}`;
    jump.onclick = () => { $("video").currentTime = t.first_seen; };
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = colour(t.id);
    const first = document.createElement("td");
    first.append(swatch, jump);
    row.append(first);
    for (const text of [`${t.first_seen.toFixed(2)} s`, `${t.last_seen.toFixed(2)} s`, t.frames_visible]) {
      row.insertCell().textContent = text;
    }
    return row;
  }));
  $("result").hidden = false;
  $("video").play().catch(() => { /* autoplay blocked: the controls still work */ });
}

async function track(file) {
  showError("");
  $("video").pause();
  $("result").hidden = true;
  setBusy(true);
  setProgress(0, "Uploading…");
  try {
    showResult(await waitForResult(await upload(file)));
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false);
  }
}

$("file").onchange = (e) => e.target.files[0] && choose(e.target.files[0]);
$("form").onsubmit = (e) => { e.preventDefault(); if (chosen && !busy) track(chosen); };
document.querySelectorAll("[data-sample]").forEach((button) => {
  button.onclick = async () => {
    const name = button.dataset.sample;
    const response = await fetch(`/samples/${name}`);
    if (!response.ok) return showError("The sample could not be loaded.");
    await choose(new File([await response.blob()], name, { type: "video/mp4" }));
    if (chosen) track(chosen);
  };
});
for (const [name, over] of [["dragover", true], ["dragleave", false], ["drop", false]]) {
  $("drop").addEventListener(name, (e) => {
    e.preventDefault();
    $("drop").classList.toggle("over", over);
    if (name === "drop" && e.dataTransfer.files[0]) choose(e.dataTransfer.files[0]);
  });
}

async function checkHealth() {
  try {
    const h = await (await fetch("/health")).json();
    $("health").textContent = h.ready
      ? `Service ready. Tracker version ${h.tracker_version}.`
      : `Service not ready: ${h.detector.message}`;
    if (!h.ready) setTimeout(checkHealth, 2000);
  } catch {
    $("health").textContent = "The tracking service cannot be reached. Retrying…";
    setTimeout(checkHealth, 2000);
  }
}
checkHealth();
