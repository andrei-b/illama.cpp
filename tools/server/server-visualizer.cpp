#include "server-visualizer.h"

#include "server-common.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>

using json = nlohmann::ordered_json;

namespace {

struct visualizer_event {
    uint64_t sequence;
    std::string data;
};

class visualizer_bus {
public:
    void set_enabled(bool value) {
        enabled.store(value, std::memory_order_release);
    }

    bool is_enabled() const {
        return enabled.load(std::memory_order_acquire);
    }

    void publish(const std::string & type, const json & payload) {
        if (!is_enabled()) {
            return;
        }

        json event = {
            { "type", type },
            { "timestamp_us", std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count() },
            { "data", payload },
        };

        std::lock_guard<std::mutex> lock(mutex);
        events.push_back({ next_sequence++, safe_json_to_str(event) });
        while (events.size() > max_events) {
            events.pop_front();
        }
        changed.notify_all();
    }

    uint64_t cursor() const {
        std::lock_guard<std::mutex> lock(mutex);
        // A newly opened dashboard follows live inference instead of replaying
        // token text from an earlier request.
        return next_sequence;
    }

    bool next(uint64_t & cursor, std::string & output, const std::function<bool()> & should_stop) {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            if (should_stop()) {
                return false;
            }

            if (!events.empty() && cursor < events.front().sequence) {
                cursor = events.front().sequence;
            }

            for (const auto & event : events) {
                if (event.sequence >= cursor) {
                    cursor = event.sequence + 1;
                    output = "id: " + std::to_string(event.sequence) +
                             "\nevent: inference\ndata: " + event.data + "\n\n";
                    return true;
                }
            }

            if (changed.wait_for(lock, std::chrono::seconds(10)) == std::cv_status::timeout) {
                output = ": keep-alive\n\n";
                return true;
            }
        }
    }

private:
    static constexpr size_t max_events = 2048;

    std::atomic<bool> enabled{false};
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::deque<visualizer_event> events;
    uint64_t next_sequence = 1;
};

visualizer_bus & bus() {
    static visualizer_bus instance;
    return instance;
}

const char * dashboard_html = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>llama.cpp inference visualizer</title>
<style>
:root{color-scheme:dark;--bg:#090d16;--panel:#111827;--line:#263244;--muted:#91a0b7;--text:#edf3ff;--blue:#60a5fa;--cyan:#22d3ee;--green:#34d399;--amber:#fbbf24;--red:#fb7185}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 20% 0,#132039 0,var(--bg) 38%);color:var(--text);font:14px Inter,ui-sans-serif,system-ui,sans-serif}
header{display:flex;align-items:center;justify-content:space-between;padding:22px 28px;border-bottom:1px solid var(--line);background:#090d16cc;position:sticky;top:0;z-index:2;backdrop-filter:blur(12px)}
h1{font-size:19px;margin:0}.brand{color:var(--cyan)}.status{display:flex;align-items:center;gap:8px;color:var(--muted)}.dot{width:9px;height:9px;border-radius:50%;background:#64748b}.dot.live{background:var(--green);box-shadow:0 0 12px var(--green)}
main{padding:22px 28px 40px;max-width:1500px;margin:auto}.summary{display:grid;grid-template-columns:repeat(4,minmax(160px,1fr));gap:14px;margin-bottom:14px}
.card,.panel{background:linear-gradient(145deg,#141d2d,#0f1624);border:1px solid var(--line);border-radius:12px;box-shadow:0 12px 30px #0003}.card{padding:16px}.label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.08em}.value{font-size:25px;font-weight:650;margin-top:8px;font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:1.2fr .8fr;gap:14px}.panel{padding:17px;min-height:270px}.panel h2{font-size:14px;margin:0 0 15px;color:#dbeafe}.slots{display:grid;gap:10px}.slot{border:1px solid var(--line);border-radius:9px;padding:12px;background:#0b1220}.slot-head{display:flex;justify-content:space-between;margin-bottom:9px}.phase{font-size:11px;border-radius:99px;padding:3px 8px;background:#1e293b;color:var(--blue)}.bar{height:7px;background:#202b3c;border-radius:9px;overflow:hidden}.bar>i{display:block;height:100%;background:linear-gradient(90deg,var(--blue),var(--cyan));transition:width .2s}.meta{display:flex;gap:18px;color:var(--muted);font-size:12px;margin-top:8px}
.tokens{height:360px;overflow:auto;display:flex;align-content:flex-start;align-items:flex-start;flex-wrap:wrap;gap:5px}.token{max-width:240px;padding:6px 8px;background:#172033;color:var(--text);border:1px solid #2b3a53;border-radius:6px;font-family:ui-monospace,monospace;font-size:14px;white-space:pre-wrap;overflow-wrap:anywhere;cursor:pointer}.token:hover,.token.selected{border-color:var(--cyan);box-shadow:0 0 0 1px #22d3ee55}.token small{color:var(--muted);margin-left:7px}
.timeline{height:160px;display:flex;align-items:flex-end;gap:3px;border-bottom:1px solid var(--line);padding-top:12px}.tick{flex:1;min-width:3px;max-width:12px;background:linear-gradient(var(--cyan),var(--blue));border-radius:3px 3px 0 0}.empty{color:var(--muted);padding:28px 4px}
.lookup{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:14px}.lookup input{flex:1;min-width:220px;background:#09111f;color:var(--text);border:1px solid var(--line);border-radius:7px;padding:10px 12px}.lookup button,.token-choice{background:#173457;color:#dff6ff;border:1px solid #28618d;border-radius:7px;padding:9px 13px;cursor:pointer}.lookup button:hover,.token-choice:hover{border-color:var(--cyan)}.selection{color:var(--muted);margin-bottom:13px}.selection b{color:var(--text);font-family:ui-monospace,monospace}.choices{display:flex;gap:6px;flex-wrap:wrap;margin:-5px 0 14px}.neighbor-grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.neighbor-box{border:1px solid var(--line);background:#0b1220;border-radius:9px;padding:13px;min-height:190px}.neighbor-box h3{font-size:13px;margin:0 0 10px;color:#dbeafe}.neighbor-list{display:grid;gap:6px}.neighbor{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:10px;padding:8px 9px;border-radius:6px;background:#131d2d;font-family:ui-monospace,monospace}.neighbor span:first-child{overflow-wrap:anywhere}.score{color:var(--cyan);font-variant-numeric:tabular-nums}.hint{color:var(--muted);font-size:12px}.error{color:var(--red)}
@media(max-width:850px){.summary{grid-template-columns:1fr 1fr}.grid{grid-template-columns:1fr}header,main{padding-left:16px;padding-right:16px}}
@media(max-width:650px){.neighbor-grid{grid-template-columns:1fr}}
</style>
</head>
<body>
<header><h1><span class="brand">llama.cpp</span> inference visualizer</h1><div class="status"><span id="dot" class="dot"></span><span id="connection">connecting</span></div></header>
<main>
  <section class="summary">
    <div class="card"><div class="label">Phase</div><div class="value" id="phase">idle</div></div>
    <div class="card"><div class="label">Generated tokens</div><div class="value" id="count">0</div></div>
    <div class="card"><div class="label">Generation speed</div><div class="value"><span id="speed">0.0</span> t/s</div></div>
    <div class="card"><div class="label">Last token latency</div><div class="value"><span id="latency">—</span> ms</div></div>
  </section>
  <section class="grid">
    <div class="panel"><h2>Active slots and KV context</h2><div id="slots" class="slots"><div class="empty">Waiting for an inference request…</div></div></div>
    <div class="panel"><h2>Token latency</h2><div id="timeline" class="timeline"></div><div class="meta"><span>Each bar is one generated token</span><span id="maxLatency"></span></div></div>
    <div class="panel" style="grid-column:1/-1"><h2>Generated token stream</h2><div id="tokens" class="tokens"><div class="empty">Generated tokens will appear here.</div></div></div>
    <div class="panel" style="grid-column:1/-1">
      <h2>Token neighbors</h2>
      <form id="lookup" class="lookup"><input id="tokenQuery" aria-label="Token ID or token text" placeholder="Enter a token ID or token text" autocomplete="off"><button type="submit">Inspect token</button></form>
      <div id="tokenChoices" class="choices"></div>
      <div id="selection" class="selection" aria-live="polite">Click a generated token or enter an ID/text above.</div>
      <div class="neighbor-grid">
        <div class="neighbor-box"><h3>Highest-probability alternatives at this generation step</h3><div id="probabilityNeighbors" class="neighbor-list" aria-live="polite"><div class="hint">Select a generated token to see its alternatives.</div></div></div>
        <div class="neighbor-box"><h3>Closest input embeddings (cosine similarity)</h3><div id="embeddingNeighbors" class="neighbor-list" aria-live="polite"><div class="hint">Select any vocabulary token to query the model.</div></div></div>
      </div>
    </div>
  </section>
</main>
<script>
const $=id=>document.getElementById(id), state={tokens:0,start:0,latencies:[],slots:new Map(),tokenEvents:[],selectedElement:null,selectionSeq:0};
const esc=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
const pieceText=p=>Array.isArray(p)?p.map(x=>`\\x${Number(x).toString(16).padStart(2,"0").toUpperCase()}`).join(""):String(p??"");
function renderSlots(items){
  const active=items.filter(s=>s.is_processing);
  $("slots").innerHTML=active.length?active.map(s=>{
    const used=s.kv_tokens||0, total=s.n_ctx||1, pct=Math.min(100,100*used/total);
    return `<div class="slot"><div class="slot-head"><b>Slot ${s.id}</b><span class="phase">${esc(s.phase)}</span></div><div class="bar"><i style="width:${pct}%"></i></div><div class="meta"><span>KV ${used.toLocaleString()} / ${total.toLocaleString()}</span><span>cached ${s.cached_tokens||0}</span><span>generated ${s.generated_tokens||0}</span></div></div>`;
  }).join(""):'<div class="empty">No active slots.</div>';
  $("phase").textContent=active.length?active.map(x=>x.phase).join(", "):"idle";
}
function renderTimeline(){
  const values=state.latencies.slice(-120), max=Math.max(1,...values);
  $("timeline").innerHTML=values.map(v=>`<i class="tick" title="${v.toFixed(2)} ms" style="height:${Math.max(3,100*v/max)}%"></i>`).join("");
  $("maxLatency").textContent=values.length?`scale: ${max.toFixed(1)} ms`:"";
}
function renderNeighbors(id,items,kind){
  const target=$(id);
  if(!items||!items.length){
    target.innerHTML=`<div class="hint">${kind==="probability"?"No step-specific alternatives are available. Generate normally (not speculative) and click that token.":"No embedding neighbors returned."}</div>`;
    return;
  }
  target.innerHTML=items.map(x=>{
    const value=kind==="probability"?`${(100*x.probability).toFixed(3)}%`:Number(x.similarity).toFixed(4);
    return `<div class="neighbor"><span>${esc(x.text||"")} <span class="hint">#${x.id}</span></span><span class="score">${value}</span></div>`;
  }).join("");
}
async function inspectToken(tokenId,text="",probabilityNeighbors=null,element=null){
  const selectionSeq=++state.selectionSeq;
  if(state.selectedElement){
    state.selectedElement.classList.remove("selected");
    state.selectedElement.setAttribute("aria-pressed","false");
  }
  state.selectedElement=element;
  if(element){
    element.classList.add("selected");
    element.setAttribute("aria-pressed","true");
  }

  const latest=[...state.tokenEvents].reverse().find(x=>x.token_id===tokenId);
  const alternatives=probabilityNeighbors??latest?.probability_neighbors??[];
  const displayText=text||latest?.text||"";
  $("selection").innerHTML=`Selected <b>${esc(displayText)}</b> <span class="hint">#${tokenId}</span>`;
  renderNeighbors("probabilityNeighbors",alternatives,"probability");
  $("embeddingNeighbors").innerHTML='<div class="hint">Scanning the model embedding table…</div>';

  try{
    const response=await fetch("./visualizer/token-neighbors",{
      method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({token_id:tokenId,k:12})
    });
    const data=await response.json();
    if(!response.ok)throw new Error(data.error?.message||`HTTP ${response.status}`);
    if(selectionSeq!==state.selectionSeq)return;
    renderNeighbors("embeddingNeighbors",data.embedding_neighbors,"embedding");
  }catch(error){
    if(selectionSeq!==state.selectionSeq)return;
    $("embeddingNeighbors").innerHTML=`<div class="error">${esc(error.message)}</div>`;
  }
}
$("lookup").addEventListener("submit",async event=>{
  event.preventDefault();
  const query=$("tokenQuery").value.trim();
  $("tokenChoices").innerHTML="";
  if(!query)return;

  if(/^\d+$/.test(query)){
    inspectToken(Number(query));
    return;
  }

  $("selection").textContent="Tokenizing selection…";
  try{
    const response=await fetch("./tokenize",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({content:query,add_special:false,parse_special:true,with_pieces:true})
    });
    const data=await response.json();
    if(!response.ok)throw new Error(data.error?.message||`HTTP ${response.status}`);
    if(!data.tokens?.length)throw new Error("That text did not produce any tokens.");
    const tokens=data.tokens.map(x=>({id:x.id,text:pieceText(x.piece)}));
    if(tokens.length>1){
      $("tokenChoices").innerHTML=tokens.map((x,i)=>`<button class="token-choice" type="button" data-index="${i}">${esc(x.text||"")} <span class="hint">#${x.id}</span></button>`).join("");
      $("tokenChoices").querySelectorAll("button").forEach(button=>button.addEventListener("click",()=>{
        const selected=tokens[Number(button.dataset.index)];
        inspectToken(selected.id,selected.text);
      }));
    }
    inspectToken(tokens[0].id,tokens[0].text);
  }catch(error){
    $("selection").innerHTML=`<span class="error">${esc(error.message)}</span>`;
  }
});
function onEvent(event){
  const msg=JSON.parse(event.data), d=msg.data;
  if(msg.type==="slots"){renderSlots(d.slots||[])}
  if(msg.type==="phase"){
    $("phase").textContent=d.phase;
    if(d.phase==="starting"){
      state.tokens=0; state.start=0; state.latencies=[];
      $("count").textContent="0"; $("speed").textContent="0.0"; $("latency").textContent="—";
      state.tokenEvents=[]; state.selectedElement=null; state.selectionSeq++;
      $("timeline").innerHTML=""; $("tokens").innerHTML='<div class="empty">Processing prompt…</div>';
      $("tokenChoices").innerHTML="";
      $("selection").textContent="Click a generated token or enter an ID/text above.";
      $("probabilityNeighbors").innerHTML='<div class="hint">Select a generated token to see its alternatives.</div>';
      $("embeddingNeighbors").innerHTML='<div class="hint">Select any vocabulary token to query the model.</div>';
    }
  }
  if(msg.type==="token"){
    if(!state.start)state.start=performance.now();
    state.tokens++; $("count").textContent=state.tokens;
    $("latency").textContent=d.latency_ms.toFixed(2);
    state.latencies.push(d.latency_ms); renderTimeline();
    const elapsed=(performance.now()-state.start)/1000;
    $("speed").textContent=(state.tokens/Math.max(.001,elapsed)).toFixed(1);
    if(state.tokens===1)$("tokens").innerHTML="";
    state.tokenEvents.push(d);
    const el=document.createElement("button"); el.type="button"; el.className="token"; el.setAttribute("aria-pressed","false");
    el.innerHTML=`${esc(d.text||"")}<small>#${d.token_id}</small>`;
    el.title=`Token #${d.token_id} · ${d.latency_ms.toFixed(2)} ms · click for neighbors`;
    el.addEventListener("click",()=>inspectToken(d.token_id,d.text,d.probability_neighbors||[],el));
    $("tokens").appendChild(el); $("tokens").scrollTop=$("tokens").scrollHeight;
  }
}
const source=new EventSource("./visualizer/events");
source.addEventListener("inference",onEvent);
source.onopen=()=>{$("dot").classList.add("live");$("connection").textContent="live"};
source.onerror=()=>{$("dot").classList.remove("live");$("connection").textContent="reconnecting"};
</script>
</body></html>)HTML";

} // namespace

void server_visualizer_set_enabled(bool enabled) {
    bus().set_enabled(enabled);
}

bool server_visualizer_enabled() {
    return bus().is_enabled();
}

void server_visualizer_publish(const std::string & type, const json & payload) {
    bus().publish(type, payload);
}

server_http_res_ptr server_visualizer_dashboard(const server_http_req &) {
    auto res = std::make_unique<server_http_res>();
    res->content_type = "text/html; charset=utf-8";
    res->headers["Cache-Control"] = "no-store";
    res->data = dashboard_html;
    return res;
}

server_http_res_ptr server_visualizer_events(const server_http_req & req) {
    auto res = std::make_unique<server_http_res>();
    res->content_type = "text/event-stream";
    res->headers["Cache-Control"] = "no-cache";
    res->headers["X-Accel-Buffering"] = "no";

    auto cursor = std::make_shared<uint64_t>(bus().cursor());
    res->data = "retry: 1000\n\n";
    res->next = [cursor, should_stop = req.should_stop](std::string & output) {
        return bus().next(*cursor, output, should_stop);
    };
    return res;
}
