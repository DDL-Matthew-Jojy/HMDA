import { useEffect, useState } from 'react'

export function useApi<T=any>(path:string) {
  const [data,setData]=useState<T|null>(null),[error,setError]=useState(''),[loading,setLoading]=useState(true),[retry,setRetry]=useState(0)
  useEffect(()=>{const controller=new AbortController();setLoading(true);setError('');setData(null)
    fetch(new URL(`api/${path}`,document.baseURI),{signal:controller.signal})
      .then(async r=>{const body=await r.json();if(!r.ok)throw new Error(body.error?.message||'This view is unavailable. Check artifact readiness.');return body})
      .then(setData).catch(e=>{if(e.name!=='AbortError')setError(e.message)}).finally(()=>{if(!controller.signal.aborted)setLoading(false)})
    return ()=>controller.abort()
  },[path,retry])
  return {data,error,loading,reload:()=>setRetry(v=>v+1)}
}

/** POST helper that surfaces the server's own message, including the model's
 *  field-level rejection, rather than a generic failure string. */
export async function post(path:string, body:any){
  const response=await fetch(new URL(`api/${path}`,document.baseURI),
    {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
  const data=await response.json().catch(()=>({}))
  if(!response.ok){
    const detail=data.error?.message ?? data.detail
    throw new Error(typeof detail==='string'?detail
      :Array.isArray(detail)?detail.map((d:any)=>`${(d.loc||[]).slice(-1)[0]}: ${d.msg}`).join('; ')
      :'The request failed. Check the values and try again.')
  }
  return data
}

export const pct=(v:number|null|undefined,digits=2)=>v==null?'—':`${(v*100).toFixed(digits)}%`
export const num=(v:number|null|undefined)=>v==null?'—':Math.round(v).toLocaleString()
export const dec=(v:number|null|undefined,digits=3)=>v==null?'—':v.toFixed(digits)
export const label=(s:string)=>s.replace(/_/g,' ')
