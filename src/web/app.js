const $ = id => document.getElementById(id);
const STORAGE_KEY = 'dental_agent_conversations_v1';
const ACTIVE_KEY = 'dental_agent_active_conv_v1';
const MAX_SAVED_CONVS = 30;
let session = null, sessionForConv = null, activeConvId = null;
let conversations = [];
let ready = false, busy = false, stopped = false, statusTimer = null;

function genId(){return 'c_' + Date.now().toString(36) + '_' + Math.random().toString(36).slice(2,8);}
function loadConversations(){
  try{
    const raw = localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    conversations = Array.isArray(parsed) ? parsed.filter(c => c && typeof c.id === 'string' && Array.isArray(c.messages)) : [];
  }catch(_e){conversations = [];}
}
function saveConversations(){
  conversations.sort((a,b) => (b.updatedAt||0) - (a.updatedAt||0));
  if(conversations.length > MAX_SAVED_CONVS)conversations = conversations.slice(0, MAX_SAVED_CONVS);
  while(conversations.length >= 0){
    try{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
      if(activeConvId)localStorage.setItem(ACTIVE_KEY, activeConvId);
      else localStorage.removeItem(ACTIVE_KEY);
      return;
    }catch(_e){
      if(conversations.length <= 1)return;
      conversations.pop();
    }
  }
}
function compactResultForStorage(result){
  if(!result)return null;
  const kn = result.knowledge || {};
  const a2 = kn.a2_answer || null;
  const a3 = kn.supplementation || null;
  const fa = result.final_answer || null;
  return {
    status: result.status,
    decision: result.decision || null,
    models: result.models || null,
    trace: Array.isArray(result.trace) ? result.trace : [],
    knowledge: {
      a2_answer: a2 ? {status: a2.status, citations: a2.citations, protocol: a2.protocol} : undefined,
      supplementation: a3 ? {status: a3.status, role: a3.role} : undefined,
      error: kn.error || undefined,
    },
    final_answer: fa ? {status: fa.status, evidence_basis: fa.evidence_basis, model_used: fa.model_used, single_source_bypass: fa.single_source_bypass, audit_issues: fa.audit_issues, sources: fa.sources} : undefined,
    error: result.error || undefined,
  };
}
function formatShortTime(ts){
  if(!ts)return '';
  const d = new Date(ts);
  const now = new Date();
  const sameDay = d.getFullYear()===now.getFullYear() && d.getMonth()===now.getMonth() && d.getDate()===now.getDate();
  if(sameDay)return d.toLocaleTimeString('vi-VN',{hour:'2-digit',minute:'2-digit'});
  return d.toLocaleDateString('vi-VN',{day:'2-digit',month:'2-digit'});
}
function getConv(id){return conversations.find(c => c.id === id) || null;}
function backendHistoryForConv(conv){
  if(!conv || !Array.isArray(conv.messages))return [];
  return conv.messages
    .filter(m => (m.role==='user'||m.role==='assistant') && typeof m.text==='string' && m.text.trim())
    .map(m => ({role: m.role, content: m.text.trim()}))
    .slice(-12);
}
function renderHistoryList(){
  const list = $('history-list');
  const clearBtn = $('clear-history');
  if(!list)return;
  if(clearBtn)clearBtn.hidden = conversations.length === 0;
  list.innerHTML = '';
  if(!conversations.length){
    const empty = document.createElement('div');
    empty.className = 'history-empty';
    empty.textContent = 'Chưa có hội thoại nào.';
    list.append(empty);
    return;
  }
  for(const conv of conversations){
    const item = document.createElement('div');
    item.className = 'history-item' + (conv.id === activeConvId ? ' active' : '');
    const main = document.createElement('div');
    main.className = 'history-main';
    const title = document.createElement('div');
    title.className = 'history-title';
    title.textContent = conv.title || 'Hội thoại mới';
    title.title = conv.title || '';
    const turns = Math.max(1, Math.ceil((conv.messages || []).length / 2));
    const meta = document.createElement('div');
    meta.className = 'history-meta';
    meta.textContent = `${turns} lượt · ${formatShortTime(conv.updatedAt || conv.createdAt)}`;
    main.append(title, meta);
    const del = document.createElement('button');
    del.type = 'button';
    del.className = 'history-del';
    del.title = 'Xóa hội thoại này';
    del.setAttribute('aria-label', 'Xóa hội thoại');
    del.textContent = '×';
    del.addEventListener('click', e => {
      e.stopPropagation();
      if(busy)return;
      conversations = conversations.filter(c => c.id !== conv.id);
      if(activeConvId === conv.id){
        activeConvId = null; session = null; sessionForConv = null;
        document.querySelectorAll('.turn').forEach(x => x.remove());
        $('welcome').hidden = false;
      }
      saveConversations();
      renderHistoryList();
    });
    item.append(main, del);
    item.addEventListener('click', () => {
      if(busy || activeConvId === conv.id)return;
      openConversation(conv.id);
    });
    list.append(item);
  }
}
function openConversation(convId){
  const conv = getConv(convId);
  if(!conv)return;
  activeConvId = conv.id;
  if(sessionForConv !== conv.id){session = null; sessionForConv = null;}
  document.querySelectorAll('.turn').forEach(x => x.remove());
  if(!conv.messages.length){
    $('welcome').hidden = false;
  }else{
    $('welcome').hidden = true;
    for(const m of conv.messages){
      addMessage(m.role, m.text, m.result || null, m.elapsed ?? 0);
    }
  }
  saveConversations();
  renderHistoryList();
  notice('Đã mở lại hội thoại. Bạn có thể hỏi tiếp ngay trong mạch trò chuyện này.');
}
async function api(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Chưa kết nối được ứng dụng.');
  return data;
}
function controls() { $('message').disabled = !ready || busy; $('send').disabled = !ready || busy; $('image').disabled = !ready || busy; }
function notice(text, error=false) { $('notice').textContent=text; $('notice').classList.toggle('error',error); }
function scroll() { $('conversation').scrollTop=$('conversation').scrollHeight; }
function escHtml(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}
function fmtInline(s){
  let h=escHtml(s);
  h=h.replace(/\*\*([^*\n]+)\*\*/g,'<strong>$1</strong>');
  h=h.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g,'$1<em>$2</em>');
  h=h.replace(/\[((?:I|P)\d+(?:\s*,\s*(?:I|P)\d+)*)\]/g,'<span class="cite">[$1]</span>');
  h=h.replace(/(https?:\/\/[^\s<]+)/g,u=>{const clean=u.replace(/[.,;)]+$/,'');const trail=u.slice(clean.length);return `<a href="${clean}" target="_blank" rel="noopener noreferrer">${clean}</a>${trail}`;});
  return h;
}
function renderAssistantBody(text){
  const parts=String(text||'').split(/\n+\s*Nguồn tài liệu:\s*\n/);
  const main=parts[0]||'';
  const refs=parts.slice(1).join('\n').trim();
  const lines=main.split('\n');
  let html='',inUl=false;
  const closeUl=()=>{if(inUl){html+='</ul>';inUl=false;}};
  for(const raw of lines){
    const line=raw.trim();
    if(!line){closeUl();continue;}
    const mHead=line.match(/^#{1,4}\s+(.*)$/);
    const mBullet=line.match(/^[-•+]\s+(.*)$/);
    if(mHead){closeUl();html+=`<h4>${fmtInline(mHead[1])}</h4>`;}
    else if(mBullet){if(!inUl){html+='<ul>';inUl=true;}html+=`<li>${fmtInline(mBullet[1])}</li>`;}
    else{closeUl();html+=`<p>${fmtInline(line)}</p>`;}
  }
  closeUl();
  if(refs){
    const items=refs.split('\n').map(x=>x.trim()).filter(Boolean).map(x=>`<li>${fmtInline(x)}</li>`).join('');
    html+=`<div class="sources-box"><div class="sources-title">Nguồn tài liệu</div><ul>${items}</ul></div>`;
  }
  return html;
}
function addMessage(role, text, result, elapsed) {
  $('welcome').hidden=true;
  const turn=document.createElement('div');turn.className='turn '+role;
  const wrap=document.createElement('div');wrap.className='bubble';
  if(role==='assistant'){const author=document.createElement('div');author.className='author';author.textContent='DENTAL ASSISTANT';wrap.append(author);}
  const content=document.createElement('div');
  if(role==='assistant'){content.className='md-body';content.innerHTML=renderAssistantBody(text);}
  else{content.textContent=text;}
  wrap.append(content);
  if(result){
    const details=document.createElement('details');details.className='details';
    const summary=document.createElement('summary');summary.textContent=`Chi tiết xử lý · ${elapsed}s`;details.append(summary);
    const panel=document.createElement('div');panel.className='detail-content';
    for(const step of result.trace || []){
      const row=document.createElement('div');row.className='trace-row';
      const name=document.createElement('span');name.textContent=step.step;
      const time=document.createElement('span');time.textContent=`${step.status} · ${(step.milliseconds/1000).toFixed(1)}s`;
      row.append(name,time);panel.append(row);
    }
    const json=document.createElement('pre');json.className='json';
    json.textContent=JSON.stringify({decision:result.decision,models:result.models,retrieval:result.knowledge?.internal_retrieval,a2_answer:result.knowledge?.a2_answer,a2_draft:result.knowledge?.draft,a3_supplementation:result.knowledge?.supplementation,a3_verification:result.knowledge?.verification,synthesis:result.final_answer,vision:result.vision,error:result.error||result.knowledge?.error},null,2);
    panel.append(json);details.append(panel);wrap.append(details);
  }
  turn.append(wrap);$('conversation').append(turn);scroll();
}
async function refreshStatus(){
  if(stopped)return;
  try{
    const wasReady=ready;const state=await api('/api/status');ready=state.status==='ready';
    const stopBtn=$('stop-server');
    if(stopBtn && state.can_shutdown){stopBtn.hidden=false;stopBtn.disabled=stopped;}
    $('status').textContent=ready?'Model sẵn sàng':state.status==='error'?'Lỗi khởi động':(state.stage||'Đang nạp model');
    $('status').className='status '+(ready?'':state.status==='error'?'error':'loading');
    if(state.status==='error'){
      notice(state.error,true);
      if(statusTimer){clearInterval(statusTimer);statusTimer=null;}
    }else if(ready){
      // Dừng poll khi đã sẵn sàng & rảnh để Modal có thể tự ngủ (Scale-to-Zero) kể cả khi quên đóng tab.
      if(statusTimer){clearInterval(statusTimer);statusTimer=null;}
      if(!wasReady && !busy)notice('Hỏi về kiến thức nha khoa hoặc thử tiếp một câu trong cùng hội thoại.');
    }
    controls();
  }catch(error){if(stopped)return;ready=false;$('status').textContent='Mất kết nối';$('status').className='status error';notice('Ứng dụng chưa kết nối. Kiểm tra cửa sổ đang chạy web hoặc tải lại trang.',true);controls();}
}
async function stopServer(){
  const btn=$('stop-server');
  if(!btn || stopped)return;
  if(busy){notice('Đang có câu hỏi được xử lý, vui lòng đợi xong rồi hãy tắt server.',true);return;}
  if(!window.confirm('Tắt server GPU trên Modal ngay bây giờ để dừng tốn credit?\n(Lần sau muốn dùng lại chỉ cần mở lại link hoặc bấm F5.)'))return;
  btn.disabled=true;
  $('status').textContent='Đang tắt GPU...';$('status').className='status loading';
  try{
    await api('/api/shutdown',{});
    stopped=true;ready=false;busy=false;
    if(statusTimer){clearInterval(statusTimer);statusTimer=null;}
    controls();$('new-chat').disabled=true;
    $('status').textContent='Đã tắt server ($0)';$('status').className='status error';
    btn.textContent='↻ Bật lại';btn.disabled=false;
    btn.onclick=()=>window.location.reload();
    notice('Đã gửi lệnh tắt GPU A100-40GB về 0 container ($0). Bạn có thể đóng tab hoặc bấm "Bật lại" (F5) khi cần dùng tiếp.');
  }catch(error){
    btn.disabled=false;
    $('status').textContent=ready?'Model sẵn sàng':'Chưa tắt được';
    $('status').className='status '+(ready?'':'error');
    notice(error.message||'Không tắt được server. Thử lại sau vài giây.',true);
  }
}
if($('stop-server'))$('stop-server').addEventListener('click',stopServer);
async function newSession(seedHistory){
  const body = Array.isArray(seedHistory) && seedHistory.length ? {history: seedHistory} : {};
  session=(await api('/api/session',body)).session_id;
  sessionForConv=activeConvId;
}
function startBlankChat(){
  activeConvId=null;session=null;sessionForConv=null;
  document.querySelectorAll('.turn').forEach(x=>x.remove());
  $('welcome').hidden=false;$('message').value='';$('image').value='';
  saveConversations();renderHistoryList();
}
$('new-chat').addEventListener('click',async()=>{
  if(busy)return;
  startBlankChat();
  notice('Đã bắt đầu hội thoại mới.');
});
if($('clear-history'))$('clear-history').addEventListener('click',()=>{
  if(busy || !conversations.length)return;
  if(!window.confirm('Xóa toàn bộ lịch sử hội thoại đã lưu trên trình duyệt này?'))return;
  conversations=[];startBlankChat();
  notice('Đã xóa toàn bộ lịch sử hội thoại.');
});
document.querySelectorAll('.suggestions button').forEach(button=>button.addEventListener('click',()=>{
  if(!ready || busy)return;$('message').value=button.textContent;$('chat-form').requestSubmit();
}));
$('message').addEventListener('keydown',event=>{if(event.key==='Enter'&&!event.shiftKey&&!event.isComposing){event.preventDefault();$('chat-form').requestSubmit();}});
$('chat-form').addEventListener('submit',async event=>{
  event.preventDefault();const file=$('image').files[0];const text=$('message').value.trim() || (file?'Mô tả hình ảnh nha khoa.':'');if(!text || busy || !ready)return;
  busy=true;controls();$('new-chat').disabled=true;$('progress').hidden=false;$('stage').textContent='Đang gửi câu hỏi';$('elapsed').textContent='0s';
  try{
    let conv = activeConvId ? getConv(activeConvId) : null;
    const priorHistory = backendHistoryForConv(conv);
    if(!session || sessionForConv !== activeConvId)await newSession(priorHistory);
    let payload={session_id:session,message:text};
    if(file){
      if(file.size>6*1024*1024)throw new Error('Chọn ảnh nhỏ hơn 6 MB.');
      const data=await new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(',')[1]);r.onerror=()=>reject(new Error('Không đọc được ảnh.'));r.readAsDataURL(file);});
      payload.image={data};
    }
    const endpoint = file ? '/api/vision' : '/api/chat';
    let accepted;
    try{
      accepted=await api(endpoint,payload);
    }catch(submitErr){
      // Nếu container vừa ngủ dậy và phiên cũ trên RAM đã mất, tự tạo lại phiên kèm lịch sử đã lưu rồi gửi lại.
      if(String(submitErr.message||'').includes('Hội thoại không tồn tại')){
        await newSession(priorHistory);
        payload.session_id=session;
        accepted=await api(endpoint,payload);
      }else{
        throw submitErr;
      }
    }
    const userDisplayText = text+(file?'\n[Ảnh: '+file.name+']':'');
    if(!conv){
      const now = Date.now();
      conv = {id: genId(), title: text.slice(0, 60), createdAt: now, updatedAt: now, messages: []};
      conversations.unshift(conv);
      activeConvId = conv.id;
      sessionForConv = conv.id;
    }
    const userMsgObj = {role:'user', text:userDisplayText, createdAt:Date.now()};
    conv.messages.push(userMsgObj);
    conv.updatedAt = Date.now();
    saveConversations();renderHistoryList();
    addMessage('user',userDisplayText);$('message').value='';$('image').value='';notice(file?'Đang chạy agent ảnh. Kết quả ảnh thử nghiệm được hiển thị riêng, chưa được A3 kiểm chứng.':'Các agent đang xử lý. Bạn có thể xem thời gian và bước hiện tại bên trên.');
    let pollErrs=0, completedOk=false;
    try{
      while(true){
        let job;
        try{
          job=await api(`/api/jobs/${accepted.job_id}?session_id=${session}`);
          pollErrs=0;
        }catch(pollErr){
          pollErrs+=1;
          if(pollErrs>=3)throw pollErr;
          await new Promise(resolve=>setTimeout(resolve,2000));
          continue;
        }
        $('stage').textContent=job.stage;$('elapsed').textContent=job.elapsed_seconds+'s';
        if(job.status==='completed'){
          addMessage('assistant',job.result.display_message,job.result,job.elapsed_seconds);
          conv.messages.push({
            role:'assistant',
            text:job.result.display_message,
            elapsed:job.elapsed_seconds,
            createdAt:Date.now(),
            result:compactResultForStorage(job.result),
          });
          conv.updatedAt=Date.now();
          completedOk=true;
          saveConversations();renderHistoryList();
          const isCloud=typeof job.output==='string'&&job.output.startsWith('modal_');
          notice(isCloud?'Hoàn tất.':('Kết quả đã lưu: '+job.output),job.result.status==='error'||job.result.status==='blocked');break;
        }
        if(job.status==='failed')throw new Error(job.error);
        await new Promise(resolve=>setTimeout(resolve,1000));
      }
    }finally{
      if(!completedOk && conv){
        const idx=conv.messages.lastIndexOf(userMsgObj);
        if(idx>=0)conv.messages.splice(idx,1);
        if(!conv.messages.length){
          conversations=conversations.filter(c=>c.id!==conv.id);
          if(activeConvId===conv.id)activeConvId=null;
        }
        saveConversations();renderHistoryList();
      }
    }
  }catch(error){notice(error.message,true);}
  finally{busy=false;controls();$('new-chat').disabled=false;$('progress').hidden=true;if(ready)$('message').focus();}
});
loadConversations();
try{
  const lastId = localStorage.getItem(ACTIVE_KEY);
  if(lastId && getConv(lastId))openConversation(lastId);
  else renderHistoryList();
}catch(_e){renderHistoryList();}
refreshStatus();statusTimer=setInterval(refreshStatus,4000);
