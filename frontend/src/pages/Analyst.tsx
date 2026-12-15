import { useState } from 'react'
import { Notice, Panel, State } from '../components/UI'
import { useApi } from '../lib/api'
import { askAgent, connectAgent } from '../lib/agentFrame'

type Turn = {question:string, result?:any, error?:string, via?:string, reasons?:string[]}

/** Ask the agent deployment, falling back to this app's own analyst.
 *  Direct fetches to the agent's API return 404 from this page, so the
 *  question goes through a hidden iframe of the agent's own page, which can
 *  reach it. That also means the question runs inside the agent, which is
 *  what puts the trace in the agent's Performance tab. */
async function askThroughAgent(message:string, history:string[]):Promise<any>{
 const response=await fetch(new URL('api/analyst/agent',document.baseURI),{signal:AbortSignal.timeout(10000)})
 const data=await response.json()
 const bases=(data?.candidates||[]).map((c:any)=>c.base).filter(Boolean)
 if(!bases.length)throw new Error(data?.error||'no agent deployment available')
 await connectAgent(bases)
 return askAgent(message,history)
}

async function askThisApp(message:string, history:string[], notes:string[]):Promise<any>{
 const response=await fetch(new URL('api/analyst',document.baseURI),{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({message,history,notes:notes.slice(0,4)}),signal:AbortSignal.timeout(150000)})
 const body=await response.json()
 if(!response.ok)throw new Error(body.error?.message||'Analyst unavailable. Try a supported aggregate question.')
 return body
}

export function Analyst({embedded=false,context='overview'}:{embedded?:boolean,context?:string}){
 const [message,setMessage]=useState(''),[turns,setTurns]=useState<Turn[]>([]),[loading,setLoading]=useState(false)
 const status=useApi('analyst/status')
 async function ask(text:string){
  if(!text.trim()||loading)return
  setLoading(true);setMessage('')
  setTurns(t=>[...t,{question:text}])
  try{
   const history=turns.slice(-6).map(t=>t.question)
   const reasons:string[]=[]
   let data:any=null,via='app'
   try{data=await askThroughAgent(text,history);via='agent'}
   catch(e){reasons.push(`agent: ${e instanceof Error?e.message:'failed'}`)}
   if(!data)data=await askThisApp(text,history,reasons)
   setTurns(t=>[...t.slice(0,-1),{question:text,result:data,via,reasons}])
  }catch(e){setTurns(t=>[...t.slice(0,-1),{question:text,error:e instanceof Error?e.message:'Request failed'}])}
  finally{setLoading(false)}
 }
 const examples = context==='model' ? ['Show model performance','Explain denial recall','Show fairness groups'] : context==='fairness' ? ['Show fairness groups','Explain target','Show model performance'] : ['Show aggregate outcomes for 2025','Show trends over time','Explain target']
 return <div className={embedded?'analyst-content embedded':'analyst-content'}>{!embedded&&<Notice>Ask about aggregate historical outcomes, saved model results, fairness groups, or metric definitions. No individual lending decisions. The agent can gather and combine evidence across tools. Restate year filters when changing scope.</Notice>}
 <Panel title={embedded?'Research assistant':'Your research assistant'} subtitle={status.loading?'Checking availability…':status.error?'Analyst status unavailable':status.data?.agent_available?`${status.data.provider_label} agent configured — live access is checked when you ask a question.`:status.data?.configuration_error||'Agent unavailable: configure OpenAI or Domino AI Gateway. Basic single-tool lookup remains available.'}>
 {status.data?.provider==='openai'&&<Notice>Your question and aggregate tool results are sent to OpenAI. Individual records never are. The API key stays on the server. Full detail is in “What leaves this deployment” below.</Notice>}
 {turns.length===0&&<p className="analyst-intro">Start with a question below, or ask your own. Answers include the supporting evidence. Questions use explicit years; page filters are not automatically applied.</p>}
 <div className="analyst-examples">{examples.map(q=><button key={q} disabled={loading} onClick={()=>ask(q)}>{q}</button>)}</div>
 <div aria-live="polite" aria-busy={loading}>{turns.map((t,i)=><article className="analyst-turn" key={i}><span className="speaker">You</span><h3>{t.question}</h3>{t.error?<p role="alert">{t.error}</p>:t.result?<><span className="speaker assistant-speaker">Analyst</span><p className="analyst-answer">{t.result.answer}</p>{t.result.mode&&<p>{t.result.mode}</p>}{t.result.trace&&<details><summary>Agent activity ({t.result.steps} steps)</summary><ol>{t.result.trace.map((step:any,i:number)=><li key={i}>{step.action}: {step.tool?.name || step.evidence_ids?.join(', ') || 'Stopped'} — {step.status}{step.evidence_id&&` [${step.evidence_id}]`}{step.error&&<p role="alert">{step.error}</p>}</li>)}</ol></details>}{t.result.source&&<p><strong>Evidence:</strong> {t.result.source}</p>}{t.via&&<p className="muted">{t.via!=='app'?`Answered by the hmda-analyst agent deployment (${t.via}). Traced in its Performance tab.`:'Answered in this app. The agent deployment was unreachable, so this call is traced against the app.'}</p>}{t.reasons&&t.reasons.length>0&&<details><summary>Why the agent was not used</summary><ul>{t.reasons.map((r,i)=><li key={i}>{r}</li>)}</ul></details>}{t.result.evidence&&<details><summary>Supporting evidence</summary><pre>{JSON.stringify(t.result.evidence,null,2)}</pre></details>}<p>{t.result.target_note}</p><p className="muted">{t.result.limitations}</p></>:<p role="status">Reading aggregate evidence…</p>}</article>)}</div>
 <form className="analyst-compose" onSubmit={e=>{e.preventDefault();ask(message)}}><label htmlFor="analyst-question">Your aggregate question</label><textarea id="analyst-question" value={message} maxLength={2000} onChange={e=>setMessage(e.target.value)} placeholder="Ask about these results…"/><button disabled={loading||!message.trim()} type="submit">{loading?'Reading evidence…':'Ask analyst'}</button></form>
 <p className="analyst-footnote">Aggregate research only. Do not enter personal or confidential information.</p></Panel>
 {!embedded&&<Disclosure/>}</div>
}

/** Answers the three questions a reviewer actually asks: what reaches the
 *  provider, who can access what, and what the audit trail shows. */
function Disclosure(){
 const disclosure=useApi('analyst/disclosure')
 const d=disclosure.data
 return <Panel title="What leaves this deployment"
   subtitle={d?(d.leaves_domino?`Provider: ${d.provider_label}. Requests leave Domino.`:`Provider: ${d.provider_label}. No request leaves the Domino deployment.`):'Checking provider…'}>
  <State request={disclosure}>
   {d&&<><div className="disclosure">
    <div><h4>Sent to the provider</h4><ul>{d.what_is_sent.map((x:string,i:number)=><li key={i}>{x}</li>)}</ul></div>
    <div><h4>Never sent</h4><ul>{d.what_is_never_sent.map((x:string,i:number)=><li key={i}>{x}</li>)}</ul></div>
    <div><h4>Who can access what</h4><ul>{d.who_can_access.map((x:string,i:number)=><li key={i}>{x}</li>)}</ul></div>
    <div><h4>Audit trail</h4><ul>{d.audit_trail.map((x:string,i:number)=><li key={i}>{x}</li>)}</ul></div>
   </div>
   <p className="chart-note"><strong>Retention.</strong> {d.retention}</p></>}
  </State>
 </Panel>
}
