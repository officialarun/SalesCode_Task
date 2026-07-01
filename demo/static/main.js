const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const labelEl = document.getElementById("label");
const scoreEl = document.getElementById("score");
const barEl = document.getElementById("bar");

navigator.mediaDevices
  .getUserMedia({ video: { facingMode: "environment" } })
  .then((stream) => {
    video.srcObject = stream;
  })
  .catch((err) => {
    labelEl.textContent = "Camera error";
    scoreEl.textContent = String(err);
  });

let busy = false;

async function captureAndPredict() {
  if (busy || video.videoWidth === 0) return;
  busy = true;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  const dataUrl = canvas.toDataURL("image/jpeg", 0.85);

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl }),
    });
    const data = await res.json();
    const score = data.score;
    const isScreen = score > 0.5;
    labelEl.textContent = isScreen ? "SCREEN (recapture)" : "REAL";
    labelEl.style.color = isScreen ? "#d9534f" : "#3c9a3c";
    scoreEl.textContent = `score: ${score.toFixed(2)}`;
    barEl.style.width = `${score * 100}%`;
    barEl.style.background = isScreen ? "#d9534f" : "#3c9a3c";
  } catch (e) {
    scoreEl.textContent = "prediction error";
  } finally {
    busy = false;
  }
}

setInterval(captureAndPredict, 1000);
