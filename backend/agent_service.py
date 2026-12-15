"""The analyst agent as its own Domino Agent deployment.

Domino Agents run on the same hosting infrastructure as Domino Apps: a launch
script serves HTTP on port 8888, and traces from the `@add_tracing` decorated
entry point flow into the agent's monitoring dashboard. `backend.tracing`
already applies that decorator around the tool loop, so this module only has to
expose the analyst over HTTP and stay out of the way.

Deliberately not the whole application. The four report pages read published
artifacts and have nothing to do with the agent; serving them here would put a
second copy of the UI behind a second URL. This exposes the analyst alone, which
is what `backend.main._request_agent` expects to call when
`HMDA_ANALYST_AGENT_URL` names this deployment.

The experiment is left unpinned on purpose. A Domino Agent routes its own
traces; naming an experiment here would divert them away from the dashboard,
which is the same mistake that kept the App's Performance tab empty.
"""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from backend.analyst import Question, answer
from backend.data_service import DataUnavailable
from backend.tracing import tracing_status
from backend.llm_provider import provider_status
from backend.reports_v2 import Reports


@asynccontextmanager
async def _lifespan(_app):
    """Auto-instrument LLM clients before the first request, never fatally."""
    if os.getenv('HMDA_DISABLE_DOMINO_TRACING') != '1':
        try:
            import mlflow
        except Exception:
            mlflow = None
        if mlflow is not None:
            for framework in ('openai', 'anthropic'):
                try:
                    getattr(mlflow, framework).autolog()
                except Exception:
                    pass
    yield


def create_agent_app(reports=None):
    app = FastAPI(title='HMDA Analyst Agent', docs_url=None, redoc_url=None,
                  openapi_url='/api/openapi.json', lifespan=_lifespan)
    rep = reports or Reports()

    @app.exception_handler(DataUnavailable)
    async def unavailable(request: Request, exc: DataUnavailable):
        return JSONResponse(status_code=503, content={'status': 'unavailable', 'answer': str(exc)})

    @app.get('/api/health')
    def health():
        return {'status': 'alive'}

    @app.get('/api/analyst/status')
    def status():
        return {'available': True, **provider_status(), 'max_steps': 6,
                'read_only': True, **tracing_status()}

    @app.post('/api/where')
    def where(report: dict):
        """Record where this page is served and how deeply it is framed.

        The app cannot reach this deployment by any URL it can construct, and
        nothing server-side can see what the browser sees. This is logged as a
        trace so the serving path is readable from the Experiments API instead
        of being guessed at one deployment at a time.
        """
        try:
            import mlflow
            from domino.agents.tracing import init_tracing
            init_tracing()
            with mlflow.start_span(name='agent_page_location', span_type='UNKNOWN') as span:
                span.set_inputs({k: str(report.get(k))[:300] for k in
                                 ('href', 'framed', 'referrer', 'ancestors')})
                span.set_outputs({'recorded': True})
        except Exception as exc:
            return {'recorded': False, 'error': f'{type(exc).__name__}: {exc}'}
        return {'recorded': True}

    @app.post('/api/analyst')
    def analyst(question: Question):
        return answer(rep, question)

    @app.get('/', response_class=HTMLResponse)
    def index():
        """A chat page, so the agent is usable on its own URL.

        Domino's internal app-to-app routing does not reach an Agent
        deployment, so the agent cannot rely on the main application to drive
        it. Serving its own page keeps every question inside this deployment,
        which is also what puts the traces on its dashboard.
        """
        return PAGE

    return app


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HMDA Analyst Agent</title>
<style>
 :root{--ink:#373737;--muted:#777384;--line:#E3E1E8;--accent:#FF6543}
 *{box-sizing:border-box}
 body{margin:0;font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;color:var(--ink);background:#fff}
 main{max-width:760px;margin:0 auto;padding:32px 20px 120px}
 h1{font-size:22px;margin:0 0 4px}
 p.sub{color:var(--muted);margin:0 0 24px;font-size:14px}
 .turn{margin:20px 0}
 .who{font:12px/1 ui-monospace,SFMono-Regular,Menlo,monospace;letter-spacing:.04em;color:var(--muted);margin-bottom:6px}
 .you{color:var(--accent)}
 .bubble{white-space:pre-wrap}
 .cite{margin-top:10px;font-size:13px;color:var(--muted)}
 form{position:fixed;left:0;right:0;bottom:0;background:#fff;border-top:1px solid var(--line);padding:14px 20px}
 .row{max-width:760px;margin:0 auto;display:flex;gap:10px}
 input{flex:1;padding:11px 13px;border:1px solid var(--line);border-radius:6px;font:inherit}
 button{padding:11px 20px;border:0;border-radius:6px;background:var(--accent);color:#fff;font:inherit;cursor:pointer}
 button:disabled{opacity:.5;cursor:default}
</style></head><body>
<main>
 <h1>HMDA analyst agent</h1>
 <p class="sub">Answers from the published 2025 holdout reports, with the evidence it read. Aggregate research only: it does not score applicants.</p>
 <div id="log"></div>
</main>
<form id="f"><div class="row">
 <input id="q" autocomplete="off" placeholder="How does the model perform across race groups?" required>
 <button id="b">Ask</button>
</div></form>
<script>
const log=document.getElementById('log'),f=document.getElementById('f'),q=document.getElementById('q'),b=document.getElementById('b');
function turn(who,text,cls){const d=document.createElement('div');d.className='turn';
 d.innerHTML='<div class="who '+(cls||'')+'"></div><div class="bubble"></div>';
 d.querySelector('.who').textContent=who;d.querySelector('.bubble').textContent=text;log.appendChild(d);
 window.scrollTo(0,document.body.scrollHeight);return d;}
const BASE=(location.pathname.endsWith('/')?location.pathname:location.pathname+'/');
// Answer questions posted in by the HMDA app, which embeds this page hidden.
// The app cannot fetch this API directly - every URL it can construct for this
// deployment returns 404 - but this page reaches it with a relative path from
// wherever Domino actually served it. Running the question here is also the
// point: it executes in the agent, so the trace is the agent's.
window.addEventListener('message',async e=>{
 if(e.origin!==location.origin||!e.data||e.data.type!=='hmda-analyst-ask')return;
 const ask=e.data;const reply=m=>{try{e.source.postMessage(m,e.origin)}catch(err){}};
 try{
  const r=await fetch(BASE+'api/analyst',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({message:ask.message,history:ask.history||[]})});
  const ct=r.headers.get('content-type')||'';
  if(!ct.includes('application/json'))throw new Error('HTTP '+r.status+', '+ct);
  reply({type:'hmda-analyst-answer',id:ask.id,ok:r.ok,data:await r.json()});
 }catch(err){reply({type:'hmda-analyst-answer',id:ask.id,ok:false,error:String(err&&err.message||err)})}
});
function announce(){
 const seen=new Set();
 for(const w of [window.parent,window.top]){
  if(!w||w===window||seen.has(w))continue;seen.add(w);
  try{w.postMessage({type:'hmda-analyst-ready'},location.origin)}catch(e){}
 }
}
if(window.parent!==window){announce();setTimeout(announce,500);setTimeout(announce,2000);}
fetch(BASE+'api/where',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({href:location.href,framed:window.parent!==window,
  referrer:document.referrer,ancestors:String(window.location.ancestorOrigins&&window.location.ancestorOrigins.length)})}).catch(()=>{});
const history=[];
f.addEventListener('submit',async e=>{e.preventDefault();
 const text=q.value.trim();if(!text)return;q.value='';b.disabled=true;
 turn('You',text,'you');const pending=turn('Agent','Reading the reports...');
 try{
  const r=await fetch(BASE+'api/analyst',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({message:text,history:history.slice(-6)})});
  const d=await r.json();
  pending.querySelector('.bubble').textContent=d.answer||'No answer returned.';
  const cites=(d.citations||[]).map(c=>c.tool).join(', ');
  if(cites){const c=document.createElement('div');c.className='cite';
   c.textContent='Evidence: '+cites;pending.appendChild(c);}
  history.push(text);
 }catch(err){pending.querySelector('.bubble').textContent='The agent could not be reached.';}
 b.disabled=false;q.focus();});
</script></body></html>
"""

app = create_agent_app()
