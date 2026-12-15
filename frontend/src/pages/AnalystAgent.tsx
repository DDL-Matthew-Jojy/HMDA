import { useEffect, useRef, useState } from 'react'
import { Notice } from '../components/UI'
import { Disclosure } from './Analyst'
import { useApi } from '../lib/api'

/** The Analyst tab runs on the hmda-analyst agent deployment.
 *
 *  This cluster has no app-to-app HTTP route - /apps-internal/<id> is 404 for
 *  every deployment, there is no in-cluster DNS, and the SDK has no agent
 *  invocation API - so the app cannot forward a question to the agent. What
 *  does work is loading the agent's own page, which then calls its own API.
 *  Every question asked here therefore runs in the agent's container, which is
 *  what puts it in the agent's Performance tab.
 *
 *  The contextual analyst in the sidebar is unchanged and still answers in
 *  this app, tracing to the "HMDA Analyst Agent" experiment.
 */
export function AnalystAgent(){
 const agent=useApi('analyst/agent')
 const [loaded,setLoaded]=useState(false)
 const [slow,setSlow]=useState(false)
 const frame=useRef<HTMLIFrameElement|null>(null)
 const base:string|undefined=agent.data?.candidates?.[0]?.base

 useEffect(()=>{
  const onReady=(event:MessageEvent)=>{
   if(event.origin!==location.origin)return
   if((event.data as any)?.type==='hmda-analyst-ready')setLoaded(true)
  }
  window.addEventListener('message',onReady)
  const timer=setTimeout(()=>setSlow(true),9000)
  return ()=>{window.removeEventListener('message',onReady);clearTimeout(timer)}
 },[])

 const href=base?new URL(base,location.origin).toString():undefined
 return <div className="analyst-content">
  <Notice>Ask about aggregate historical outcomes, saved model results, fairness groups, or metric definitions. No individual lending decisions. Answers here run on the analyst agent deployment, so each one is recorded in its performance history.</Notice>
  {agent.error&&<p role="alert">The analyst agent could not be located. Use the Ask analyst panel on any page instead.</p>}
  {href&&<iframe ref={frame} className="agent-frame" src={href} title="HMDA analyst agent"/>}
  {href&&slow&&!loaded&&<p className="chart-note">Taking longer than usual to load. <a className="text-button" href={href} target="_blank" rel="noreferrer">Open the analyst in a new tab</a></p>}
  <Disclosure/>
 </div>
}
