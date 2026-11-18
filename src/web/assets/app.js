const $ = id => document.getElementById(id);
let session = null, ready = false, busy = false;
let currentImage = null; // { file, dataUrl, base64, name, size }

async function api(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Chưa kết nối được ứng dụng.');
  return data;
}

function controls() {
  const disabled = !ready || busy;
  $('message').disabled = disabled;
  $('send').disabled = disabled;
  $('image').disabled = disabled;
  const attachLabel = $('attach-label');
  if (attachLabel) attachLabel.classList.toggle('disabled', disabled);
}

function notice(text, error=false) {
  $('notice').textContent = text;
  $('notice').classList.toggle('error', error);
}

function scroll() {
  $('conversation').scrollTop = $('conversation').scrollHeight;
}

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

function setImage(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    notice('Chỉ chấp nhận tệp hình ảnh (JPG, PNG, WEBP).', true);
    return;
  }
  if (file.size > 6 * 1024 * 1024) {
    notice('Kích thước ảnh vượt quá giới hạn 6 MB.', true);
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    const dataUrl = reader.result;
    const base64 = dataUrl.split(',')[1];
    const name = file.name || 'Ảnh dán từ clipboard';
    currentImage = { file, dataUrl, base64, name, size: file.size };

    $('image-preview-thumb').src = dataUrl;
    $('image-preview-name').textContent = name;
    $('image-preview-size').textContent = formatBytes(file.size);
    $('image-preview-container').hidden = false;
    notice('Đã đính kèm: ' + name + ' (' + formatBytes(file.size) + '). Nhấn Enter hoặc nút gửi để gửi ảnh.');
    $('message').focus();
  };
  reader.onerror = () => {
    notice('Không thể đọc file hình ảnh.', true);
  };
  reader.readAsDataURL(file);
}

function clearImage() {
  currentImage = null;
  $('image-preview-container').hidden = true;
  $('image-preview-thumb').src = '';
  $('image-preview-name').textContent = '';
  $('image-preview-size').textContent = '';
  $('image').value = '';
}

$('image-remove-btn').addEventListener('click', () => {
  clearImage();
  notice('Đã gỡ ảnh đính kèm.');
});

// File picker input change
$('image').addEventListener('change', () => {
  if ($('image').files && $('image').files[0]) {
    setImage($('image').files[0]);
  }
});

// Clipboard Paste (Ctrl+V) handler for window and textarea
window.addEventListener('paste', event => {
  if (!ready || busy) return;
  const items = (event.clipboardData || event.originalEvent?.clipboardData)?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type && item.type.startsWith('image/')) {
      const file = item.getAsFile();
      if (file) {
        event.preventDefault();
        setImage(file);
        break;
      }
    }
  }
});

// Drag & drop support on the composer form
const form = $('chat-form');
['dragenter', 'dragover'].forEach(name => {
  form.addEventListener(name, e => {
    e.preventDefault();
    e.stopPropagation();
    if (ready && !busy) form.classList.add('drag-over');
  });
});
['dragleave', 'drop'].forEach(name => {
  form.addEventListener(name, e => {
    e.preventDefault();
    e.stopPropagation();
    form.classList.remove('drag-over');
  });
});
form.addEventListener('drop', e => {
  if (!ready || busy) return;
  const files = e.dataTransfer?.files;
  if (files && files.length > 0 && files[0].type.startsWith('image/')) {
    setImage(files[0]);
  }
});

function addMessage(role, text, result, elapsed, imageSrc) {
  $('welcome').hidden = true;
  const turn = document.createElement('div');
  turn.className = 'turn ' + role;
  const wrap = document.createElement('div');
  wrap.className = 'bubble';

  if (role === 'assistant') {
    const author = document.createElement('div');
    author.className = 'author';
    author.textContent = 'DENTAL ASSISTANT';
    wrap.append(author);
  }

  if (imageSrc) {
    const img = document.createElement('img');
    img.src = imageSrc;
    img.alt = 'Ảnh đính kèm';
    img.className = 'user-turn-image';
    wrap.append(img);
  }

  const content = document.createElement('div');
  content.textContent = text;
  wrap.append(content);

  if (result) {
    const details = document.createElement('details');
    details.className = 'details';
    const summary = document.createElement('summary');
    summary.textContent = `Chi tiết xử lý · ${elapsed}s`;
    details.append(summary);

    const panel = document.createElement('div');
    panel.className = 'detail-content';
    for (const step of result.trace || []) {
      const row = document.createElement('div');
      row.className = 'trace-row';
      const name = document.createElement('span');
      name.textContent = step.step;
      const time = document.createElement('span');
      time.textContent = `${step.status} · ${(step.milliseconds / 1000).toFixed(1)}s`;
      row.append(name, time);
      panel.append(row);
    }
    const json = document.createElement('pre');
    json.className = 'json';
    json.textContent = JSON.stringify({
      decision: result.decision,
      models: result.models,
      retrieval: result.knowledge?.internal_retrieval,
      a2_answer: result.knowledge?.a2_answer,
      a2_draft: result.knowledge?.draft,
      a3_supplementation: result.knowledge?.supplementation,
      a3_verification: result.knowledge?.verification,
      synthesis: result.final_answer,
      vision: result.vision,
      error: result.error || result.knowledge?.error
    }, null, 2);
    panel.append(json);
    details.append(panel);
    wrap.append(details);
  }

  turn.append(wrap);
  $('conversation').append(turn);
  scroll();
}

async function refreshStatus() {
  try {
    const wasReady = ready;
    const state = await api('/api/status');
    ready = state.status === 'ready';
    $('status').textContent = ready ? 'Model sẵn sàng' : (state.status === 'error' ? 'Lỗi khởi động' : 'Đang nạp model');
    $('status').className = 'status ' + (ready ? '' : (state.status === 'error' ? 'error' : 'loading'));
    if (state.status === 'error') notice(state.error, true);
    else if (ready && !wasReady && !busy) notice('Hỏi về kiến thức nha khoa hoặc thử tiếp một câu trong cùng hội thoại.');
    controls();
  } catch (error) {
    ready = false;
    $('status').textContent = 'Mất kết nối';
    $('status').className = 'status error';
    notice('Ứng dụng chưa kết nối. Kiểm tra cửa sổ đang chạy web.', true);
    controls();
  }
}

async function newSession() {
  session = (await api('/api/session', {})).session_id;
}

$('new-chat').addEventListener('click', async () => {
  if (busy) return;
  try {
    await newSession();
    document.querySelectorAll('.turn').forEach(x => x.remove());
    $('welcome').hidden = false;
    $('message').value = '';
    clearImage();
    notice('Đã bắt đầu hội thoại mới.');
  } catch (error) {
    notice(error.message, true);
  }
});

document.querySelectorAll('.suggestions button').forEach(button => button.addEventListener('click', () => {
  if (!ready || busy) return;
  $('message').value = button.textContent;
  $('chat-form').requestSubmit();
}));

$('message').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('chat-form').requestSubmit();
  }
});

$('chat-form').addEventListener('submit', async event => {
  event.preventDefault();
  const file = currentImage;
  const text = $('message').value.trim() || (file ? 'Mô tả hình ảnh nha khoa này.' : '');
  if (!text || busy || !ready) return;

  const imageToSend = currentImage;
  busy = true;
  controls();
  $('new-chat').disabled = true;
  $('progress').hidden = false;
  $('stage').textContent = 'Đang gửi câu hỏi';
  $('elapsed').textContent = '0s';

  try {
    if (!session) await newSession();
    let payload = { session_id: session, message: text };
    if (imageToSend) {
      payload.image = { data: imageToSend.base64 };
    }
    const accepted = await api(imageToSend ? '/api/vision' : '/api/chat', payload);
    addMessage('user', text, null, null, imageToSend ? imageToSend.dataUrl : null);
    $('message').value = '';
    clearImage();
    notice(imageToSend ? 'Đang chạy agent ảnh (A5). Kết quả sẽ được A1 phân tích tiếp.' : 'Các agent đang xử lý...');

    while (true) {
      const job = await api(`/api/jobs/${accepted.job_id}?session_id=${session}`);
      $('stage').textContent = job.stage;
      $('elapsed').textContent = job.elapsed_seconds + 's';
      if (job.status === 'completed') {
        addMessage('assistant', job.result.display_message, job.result, job.elapsed_seconds);
        notice('Kết quả đã lưu: ' + job.output, job.result.status === 'error' || job.result.status === 'blocked');
        break;
      }
      if (job.status === 'failed') throw new Error(job.error);
      await new Promise(resolve => setTimeout(resolve, 1000));
    }
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy = false;
    controls();
    $('new-chat').disabled = false;
    $('progress').hidden = true;
    if (ready) $('message').focus();
  }
});

refreshStatus();
setInterval(refreshStatus, 4000);
