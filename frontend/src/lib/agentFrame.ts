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

/** Load the agent page once. Rejects if it never signals ready. */
export function connectAgent(base:string, timeoutMs=25000):Promise<void>{
 if(ready)return ready
 listen()
 ready=new Promise<void>((resolve,reject)=>{
  const timer=setTimeout(()=>reject(new Error(`agent page did not load within ${timeoutMs/1000}s`)),timeoutMs)
  const onReady=(event:MessageEvent)=>{
   if(event.origin!==location.origin)return
   if((event.data as any)?.type!=='hmda-analyst-ready')return
   window.removeEventListener('message',onReady);clearTimeout(timer);resolve()
  }
  window.addEventListener('message',onReady)
  frame=document.createElement('iframe')
  frame.setAttribute('aria-hidden','true');frame.title='hmda-analyst agent'
  frame.style.cssText='position:absolute;width:0;height:0;border:0;left:-9999px'
  frame.src=new URL(base,location.origin).toString()
  frame.onerror=()=>{clearTimeout(timer);reject(new Error('agent page failed to load'))}
  document.body.appendChild(frame)
 }).catch(error=>{ready=null;if(frame){frame.remove();frame=null}throw error})
 return ready
}

export function askAgent(message:string, history:string[], timeoutMs=150000):Promise<any>{
 const target=frame?.contentWindow
 if(!target)return Promise.reject(new Error('agent page is not loaded'))
 const id=`${Date.now()}-${Math.random().toString(36).slice(2)}`
 return new Promise((resolve,reject)=>{
  const timer=setTimeout(()=>{pending.delete(id);reject(new Error('agent did not answer in time'))},timeoutMs)
  pending.set(id,{resolve:v=>{clearTimeout(timer);resolve(v)},reject:e=>{clearTimeout(timer);reject(e)}})
  target.postMessage({type:'hmda-analyst-ask',id,message,history},location.origin)
 })
}
