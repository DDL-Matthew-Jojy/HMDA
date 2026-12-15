/** Ask the hmda-analyst agent through a hidden iframe of its own page.
 *
 *  The app cannot call the agent's API directly: every URL it can build for
 *  that deployment answers 404 with HTML, confirmed from the browser. The
 *  agent's own page does reach it, with a relative path from wherever Domino
 *  served it. So the page is embedded hidden and the question is posted to it.
 *
 *  Running the question there is the point, not a workaround: it executes
 *  inside the agent deployment, so Domino attributes the trace to the agent
 *  and it appears in the agent's Performance tab.
 */
type Pending = {resolve:(v:any)=>void, reject:(e:Error)=>void}

let frame:HTMLIFrameElement|null=null
/** The agent page's own window. Domino may serve it inside its own viewer
 *  frame, so frame.contentWindow is not necessarily the agent - it may be
 *  Domino's page, with the agent nested below it. The window that announced
 *  itself is the one to talk to, whatever the nesting. */
let agentWindow:Window|null=null
let ready:Promise<void>|null=null
const pending=new Map<string,Pending>()

function listen(){
 window.addEventListener('message',event=>{
  if(event.origin!==location.origin)return
  const data:any=event.data
  if(!data||data.type!=='hmda-analyst-answer')return
  const waiter=pending.get(data.id)
  if(!waiter)return
  pending.delete(data.id)
  if(data.ok&&data.data)waiter.resolve(data.data)
  else waiter.reject(new Error(data.error||data.data?.error?.message||'Agent returned an error.'))
 })
}

/** Load the agent page once, trying each candidate URL until one announces
 *  itself. Only the browser can tell which of Domino's routes serves the
 *  agent, so both are attempted rather than chosen in advance. */
export function connectAgent(bases:string[], timeoutMs=12000):Promise<void>{
 if(ready)return ready
 listen()
 ready=(async()=>{
  const failures:string[]=[]
  for(const base of bases){
   try{await load(base,timeoutMs);return}
   catch(e){failures.push(`${base}: ${e instanceof Error?e.message:'failed'}`)}
  }
  throw new Error(failures.join(' | ')||'no agent URL to try')
 })().catch(error=>{ready=null;agentWindow=null;if(frame){frame.remove();frame=null}throw error})
 return ready
}

function load(base:string, timeoutMs:number):Promise<void>{
 return new Promise<void>((resolve,reject)=>{
  const timer=setTimeout(()=>{cleanup();reject(new Error(`no response in ${timeoutMs/1000}s`))},timeoutMs)
  const onReady=(event:MessageEvent)=>{
   if(event.origin!==location.origin)return
   if((event.data as any)?.type!=='hmda-analyst-ready')return
   agentWindow=event.source as Window
   clearTimeout(timer);window.removeEventListener('message',onReady);resolve()
  }
  const cleanup=()=>{window.removeEventListener('message',onReady);if(frame){frame.remove();frame=null}}
  window.addEventListener('message',onReady)
  frame=document.createElement('iframe')
  frame.setAttribute('aria-hidden','true');frame.title='hmda-analyst agent'
  // Given a real viewport, parked off-screen rather than collapsed. Domino
  // serves this URL as its own viewer, which renders the agent in a nested
  // frame; at 0x0 that viewer never lays out, so the agent page never loads
  // and never reports in. Off-screen keeps it invisible without that.
  frame.style.cssText='position:fixed;top:0;left:-100000px;width:1024px;height:768px;border:0;visibility:hidden'
  frame.src=new URL(base,location.origin).toString()
  frame.onerror=()=>{clearTimeout(timer);cleanup();reject(new Error('page failed to load'))}
  document.body.appendChild(frame)
 })
}

export function askAgent(message:string, history:string[], timeoutMs=150000):Promise<any>{
 const target=agentWindow
 if(!target)return Promise.reject(new Error('agent page is not loaded'))
 const id=`${Date.now()}-${Math.random().toString(36).slice(2)}`
 return new Promise((resolve,reject)=>{
  const timer=setTimeout(()=>{pending.delete(id);reject(new Error('agent did not answer in time'))},timeoutMs)
  pending.set(id,{resolve:v=>{clearTimeout(timer);resolve(v)},reject:e=>{clearTimeout(timer);reject(e)}})
  target.postMessage({type:'hmda-analyst-ask',id,message,history},location.origin)
 })
}
