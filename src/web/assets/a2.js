const get = id => document.getElementById(id);
const wait = () => new Promise(resolve => setTimeout(resolve, 1000));
let session;

async function request(url, data) {
  const response = await fetch(url, data === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
  });
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || 'Lỗi kết nối');
  return value;
}

function detail(title, content, opened = false) {
  const item = document.createElement('details');
  item.open = opened;
  const summary = document.createElement('summary');
  summary.textContent = title;
  const body = document.createElement('pre');
  body.className = 'json';
  body.textContent = content;
  item.append(summary, body);
  return item;
}

function appendInline(element, text) {
  let cursor = 0;
  for (const match of text.matchAll(/\*\*([^*\n]+)\*\*|\*([^*\n]+)\*/g)) {
    element.append(text.slice(cursor, match.index));
    const span = document.createElement(match[1] ? 'strong' : 'em');
    span.textContent = match[1] || match[2];
    element.append(span);
    cursor = match.index + match[0].length;
  }
  element.append(text.slice(cursor));
}

function renderAnswer(target, text) {
  target.replaceChildren();
  let block = null;
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) {
      block = null;
      continue;
    }
    const title = line.match(/^#{1,6}\s+(.+)$|^\*\*([^*]+)\*\*$/);
    if (title) {
      const heading = document.createElement('h3');
      appendInline(heading, title[1] || title[2]);
      target.append(heading);
      block = null;
      continue;
    }
    const bullet = line.match(/^(?:[-*•]\s+|(\d+)[.)]\s+)(.+)$/);
    if (bullet) {
      const tag = bullet[1] ? 'ol' : 'ul';
      if (block?.localName !== tag) {
        block = document.createElement(tag);
        if (bullet[1]) block.start = Number(bullet[1]);
        target.append(block);
      }
      const item = document.createElement('li');
      appendInline(item, bullet[2]);
      block.append(item);
      continue;
    }
    if (block?.localName !== 'p') {
      block = document.createElement('p');
      target.append(block);
    } else {
      block.append(document.createElement('br'));
    }
    appendInline(block, line);
  }
}

function show(result) {
  const answer = result.a2_answer || {};
  get('result').hidden = false;
  renderAnswer(get('answer'), answer.text || result.error || 'A2 chưa trả lời được.');
  const missing = answer.missing_aspects || [];
  get('gap-title').hidden = !missing.length;
  get('gaps').replaceChildren(...missing.map(text => {
    const row = document.createElement('li');
    row.textContent = text;
    return row;
  }));
  get('sources').replaceChildren(...(result.internal_evidence || []).map(source =>
    detail(`[${source.evidence_id}] ${source.title}`, source.content)));
  get('calls').replaceChildren(...(result.model_calls || []).flatMap(stage => stage.calls).map(call => {
    const label = call.stage === 'repair_fallback' ? 'Phần giữ lại' : call.repair ? 'Lượt sửa' : 'Đầu ra ban đầu';
    const verdict = call.valid === undefined ? '' : call.valid ? ' · Hợp lệ' : ' · Có lỗi';
    const content = [...(call.findings || []), call.raw || JSON.stringify(call, null, 2)].join('\n\n');
    return detail(label + verdict, content, call.valid === false);
  }));
}

get('example').onclick = () => {
  get('question').value = 'Sâu răng lâu ngày có thể tiến triển qua tủy đến vùng quanh chóp như thế nào, và nếu tình trạng viêm nhiễm không được điều trị thì hậu quả là gì?';
  get('question').focus();
};

get('a2-form').onsubmit = async event => {
  event.preventDefault();
  get('run').disabled = true;
  get('result').hidden = true;
  get('sources').replaceChildren();
  get('calls').replaceChildren();
  get('status').textContent = 'Đang gửi câu hỏi…';
  try {
    const message = get('question').value.trim();
    const {job_id} = await request('/api/a2', {session_id: session, message});
    while (true) {
      const job = await request(`/api/jobs/${job_id}?session_id=${session}`);
      if (job.status === 'failed') throw new Error(job.error);
      get('status').textContent = `${job.stage} · ${job.elapsed_seconds} giây`;
      if (job.status === 'completed') {
        show(job.result);
        const retrieval = job.result.trace?.find(step => step.step === 'a2_retrieve')?.milliseconds;
        const generation = (job.result.model_calls || []).flatMap(stage => stage.calls)
          .reduce((total, call) => total + (call.generation_seconds || 0), 0);
        if (Number.isFinite(retrieval) && generation > 0) {
          get('status').textContent += ` · Tra nguồn ${(retrieval / 1000).toFixed(1)} s · Sinh ${generation.toFixed(1)} s`;
        }
        break;
      }
      await wait();
    }
  } catch (error) {
    get('status').textContent = error.message;
  } finally {
    get('run').disabled = false;
  }
};

async function start() {
  try {
    let model;
    while (true) {
      const value = await request('/api/status');
      if (value.status === 'error') throw new Error(value.error);
      if (value.status === 'ready') {
        model = value.models?.agents?.A2;
        break;
      }
      await wait();
    }
    session = (await request('/api/session', {})).session_id;
    get('model-version').textContent = model?.run_id
      ? `A2 thinking · ${model.run_id}`
      : 'Trả lời từ kho nha khoa nội bộ';
    get('status').textContent = 'A2 sẵn sàng';
    get('run').disabled = false;
  } catch (error) {
    get('status').textContent = error.message;
  }
}
start();
