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
 /* The app's own tokens and analyst classes, so this reads as the same
    product when it is shown inside the HMDA app's Analyst tab. */
 :root{--blue:#164f87;--line:#dce0e4;--muted:#626975}
 *{box-sizing:border-box}
 body{margin:0;font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
  font-size:14px;color:#242831;background:#fff}
 main{max-width:850px;margin:0 auto;padding:24px 22px 40px}
 p{line-height:1.65;overflow-wrap:anywhere}
 .notice{display:flex;gap:10px;padding:12px 15px;background:#eef3f7;border-left:3px solid #9fb4c9;
  font-size:12px;color:#465d73;line-height:1.65;margin:0 0 24px}
 .analyst-intro{font-size:12px;color:var(--muted);line-height:1.8;margin:0}
 .analyst-examples{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}
 .analyst-examples button{font-size:11px;padding:7px 9px;text-align:left;color:var(--blue);
  border:1px solid #e0e5eb;background:#fff;border-radius:4px;cursor:pointer}
 .analyst-examples button:hover{background:#f1f4f7}
 .analyst-turn{padding:22px 0;border-top:1px solid var(--line)}
 .analyst-turn h3{font-size:14px;line-height:1.6;margin:5px 0 16px}
 .speaker{font-size:12px;font-weight:650}
 .assistant-speaker{color:var(--blue)}
 .analyst-answer{white-space:pre-line;border-left:2px solid var(--blue);padding-left:12px;
  font-size:13px;line-height:1.8;margin:0}
 .analyst-turn>p:not(.analyst-answer){font-size:11px;color:var(--muted)}
 .analyst-compose{border-top:1px solid var(--line);padding-top:18px;margin-top:20px}
 .analyst-compose label{font-size:12px;font-weight:550;display:block}
 .analyst-compose textarea{resize:vertical;display:block;width:100%;min-height:85px;max-height:220px;
  padding:12px;border:1px solid #cbd1d9;border-radius:4px;margin:10px 0;font:inherit;font-size:13px}
 .analyst-compose button{background:var(--blue);color:#fff;border:1px solid var(--blue);border-radius:4px;
  width:100%;font-size:12px;padding:9px 12px;cursor:pointer}
 .analyst-compose button:disabled{opacity:.55;cursor:not-allowed}
 .analyst-footnote{font-size:10px;color:var(--muted);line-height:1.7;margin-top:14px}
 button:focus-visible,textarea:focus-visible{outline:3px solid #347bb8;outline-offset:3px}
</style></head><body>
<main>
 <div class="notice">Answers come from the published 2025 holdout reports, with the evidence used for each one. Aggregate research only: no individual lending decisions.</div>
 <p class="analyst-intro">Start with a question below, or ask your own. Answers include the supporting evidence. Questions use explicit years; page filters are not automatically applied.</p>
 <div class="analyst-examples" id="examples"></div>
 <div id="log" aria-live="polite"></div>
 <form class="analyst-compose" id="f">
  <label for="q">Your aggregate question</label>
  <textarea id="q" maxlength="2000" placeholder="Ask about these results…"></textarea>
  <button id="b" type="submit">Ask analyst</button>
 </form>
 <p class="analyst-footnote">Aggregate research only. Do not enter personal or confidential information.</p>
</main>
<script>
const log=document.getElementById('log'),f=document.getElementById('f'),q=document.getElementById('q'),
 b=document.getElementById('b'),examples=document.getElementById('examples');
const BASE=(location.pathname.endsWith('/')?location.pathname:location.pathname+'/');
const history=[];

function el(tag,cls,text){const n=document.createElement(tag);if(cls)n.className=cls;
 if(text!==undefined)n.textContent=text;return n;}

function turn(question){
 const t=el('article','analyst-turn');
 t.appendChild(el('span','speaker','You'));
 t.appendChild(el('h3',null,question));
 const answer=el('p','analyst-answer','Reading aggregate evidence…');
 const who=el('span','speaker assistant-speaker','Analyst');
 t.appendChild(who);t.appendChild(answer);log.appendChild(t);
 t.scrollIntoView({block:'nearest'});
 return {node:t,answer};
}

async function ask(text){
 if(!text.trim()||b.disabled)return;
 q.value='';b.disabled=true;b.textContent='Reading evidence…';
 const {node,answer}=turn(text);
 try{
  const r=await fetch(BASE+'api/analyst',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({message:text,history:history.slice(-6)})});
  const d=await r.json();
  if(!r.ok)throw new Error((d.error&&d.error.message)||'Analyst unavailable. Try a supported aggregate question.');
  answer.textContent=d.answer||'No answer returned.';
  const cites=(d.citations||[]).map(c=>c.tool).join(', ');
  if(cites)node.appendChild(el('p',null,'Evidence: '+cites));
  if(d.limitations)node.appendChild(el('p',null,d.limitations));
  history.push(text);
 }catch(err){answer.textContent=(err&&err.message)||'The analyst could not be reached.';}
 b.disabled=false;b.textContent='Ask analyst';q.focus();
}

['Show model performance','Show fairness groups','Explain denial recall'].forEach(text=>{
 const button=el('button',null,text);button.type='button';
 button.addEventListener('click',()=>ask(text));examples.appendChild(button);
});
f.addEventListener('submit',e=>{e.preventDefault();ask(q.value);});

// Tell the HMDA app this page is up, so its Analyst tab can stop waiting.
// Domino serves an app inside its own viewer frame, so the app may be more
// than one level above: announce to every ancestor, not just the parent.
function announce(){
 for(const w of [window.parent,window.top]){
  if(!w||w===window)continue;
  try{w.postMessage({type:'hmda-analyst-ready'},location.origin)}catch(e){}
 }
}
if(window.parent!==window){announce();setTimeout(announce,500);setTimeout(announce,2000);}

// Report where Domino actually served this page. Nothing outside the browser
// can see that: /apps/<vanity> is a client-side route in Domino's own app, so
// every server-side probe of it answers with the shell instead of this page.
fetch(BASE+'api/where',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({href:location.href,framed:window.parent!==window,
  referrer:document.referrer,
  ancestors:String((location.ancestorOrigins&&location.ancestorOrigins.length)||0)})}).catch(()=>{});
</script></body></html>
"""

app = create_agent_app()
