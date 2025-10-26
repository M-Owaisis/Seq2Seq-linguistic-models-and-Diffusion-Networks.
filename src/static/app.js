const fileInput = document.getElementById('fileInput');
const uploadBtn = document.getElementById('uploadBtn');
const cameraStart = document.getElementById('cameraStart');
const cameraCapture = document.getElementById('cameraCapture');
const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const inputPreview = document.getElementById('inputPreview');
const outputPreview = document.getElementById('outputPreview');
const targetDomain = document.getElementById('targetDomain');
const statusEl = document.getElementById('status');

function setStatus(msg, isError = false) {
  statusEl.textContent = msg || '';
  statusEl.style.color = isError ? '#dc2626' : '#0f172a';
}

fileInput.addEventListener('change', () => {
  uploadBtn.disabled = !fileInput.files?.length;
  if (fileInput.files?.length) {
    const file = fileInput.files[0];
    const reader = new FileReader();
    reader.onload = (e) => {
      inputPreview.src = e.target.result;
    };
    reader.readAsDataURL(file);
  }
});

uploadBtn.addEventListener('click', async () => {
  if (!fileInput.files?.length) return;
  setStatus('Converting...');
  try {
    const form = new FormData();
    form.append('file', fileInput.files[0]);
    const res = await fetch('/api/convert', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Request failed');
    outputPreview.src = data.image_base64;
    targetDomain.textContent = data.target_domain;
    setStatus('Done');
  } catch (e) {
    setStatus(e.message || 'Error', true);
  }
});

cameraStart.addEventListener('click', async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    cameraCapture.disabled = false;
    setStatus('Camera ready');
  } catch (e) {
    setStatus('Unable to access camera', true);
  }
});

cameraCapture.addEventListener('click', async () => {
  setStatus('Converting...');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0);
  const dataUrl = canvas.toDataURL('image/png');
  inputPreview.src = dataUrl;
  try {
    const res = await fetch('/api/convert', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: dataUrl }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Request failed');
    outputPreview.src = data.image_base64;
    targetDomain.textContent = data.target_domain;
    setStatus('Done');
  } catch (e) {
    setStatus(e.message || 'Error', true);
  }
});


