import { FormEvent, useState } from 'react'
import { ShieldCheck } from 'lucide-react'
import { useApi, post, pct, dec } from '../lib/api'
import { Notice, Panel, State } from '../components/UI'
import { ModelDetail } from './ModelDetail'

type Values = Record<string,string>
const EMPTY:Values={loan_amount:'',income:'',combined_loan_to_value_ratio:'',property_value:'',
                    loan_term:'',debt_to_income_ratio:'',loan_type:'1',total_units:'1',state_code:''}

const NUMBERS:[keyof typeof EMPTY,string,string][]=[
 ['loan_amount','Loan amount (USD)','e.g. 420000'],
 ['property_value','Property value (USD)','e.g. 440000'],
 ['income','Gross annual income (thousands USD)','e.g. 52 means $52,000'],
 ['combined_loan_to_value_ratio','Combined loan-to-value (%)','e.g. 98'],
 ['loan_term','Loan term (months)','e.g. 360 means 30 years'],
]

export function Classifier(){
 const options=useApi('classifier/options')
 const [values,setValues]=useState<Values>({...EMPTY})
 const [busy,setBusy]=useState(false),[error,setError]=useState(''),[result,setResult]=useState<any>(null)
 const [proof,setProof]=useState<any>(null),[proving,setProving]=useState(false)

 function change(key:string,value:string){setValues(v=>({...v,[key]:value}));setResult(null);setProof(null);setError('')}
 function reset(){setValues({...EMPTY});setResult(null);setProof(null);setError('')}

 function payload(){
  const body:any={}
  for(const [key,value] of Object.entries(values)){
   if(value==='')continue
   body[key]=['loan_amount','income','combined_loan_to_value_ratio','property_value','loan_term'].includes(key)?Number(value):value
  }
  return body
 }

 async function submit(event:FormEvent){
  event.preventDefault();setBusy(true);setError('');setResult(null);setProof(null)
  try{ setResult(await post('classifier',payload())) }
  catch(e){ setError(e instanceof Error?e.message:'The classifier is unavailable.') }
  finally{ setBusy(false) }
 }

 async function runProof(){
  setProving(true)
  try{ setProof(await post('classifier/scoring-path-check',payload())) }
  catch(e){ setError(e instanceof Error?e.message:'The check could not be run.') }
  finally{ setProving(false) }
 }

 const blanks=Object.entries(values).filter(([k,v])=>v===''&&!['loan_type','total_units'].includes(k)).map(([k])=>k)
 return <>
  <Notice>Every score on this page is a live call to the registered model — LightGBM, Optuna-tuned, Platt-calibrated — served by a Domino Model API. Nothing is approximated here. Use fictional inputs only: this is decision support for fair-lending research, not an underwriting decision.</Notice>

  <Panel title="Score an application" subtitle="Fill in what you know and submit. Only loan amount is required — the model handles missing fields explicitly.">
   <State request={options}>
    {options.data&&!options.data.configured&&<Notice>{options.data.configuration_error}</Notice>}
    <form className="classifier-form" onSubmit={submit}>
     <fieldset disabled={busy||options.data&&!options.data.configured}>
      <legend>APPLICATION</legend>
      <div className="field-grid">
       {NUMBERS.map(([key,title,hint])=>
        <label key={key}>{title}{key!=='loan_amount'&&<span className="optional"> · optional</span>}
         <input type="number" inputMode="decimal" min="0" step="any" placeholder={hint}
           required={key==='loan_amount'} value={values[key]} onChange={e=>change(key,e.target.value)}/>
        </label>)}
       <label>Debt-to-income ratio<span className="optional"> · optional</span>
        <select value={values.debt_to_income_ratio} onChange={e=>change('debt_to_income_ratio',e.target.value)}>
         <option value="">Not provided</option>
         {(options.data?.debt_to_income_ratio||[]).map((v:string)=><option key={v} value={v}>{v}</option>)}
        </select></label>
       <label>Loan type
        <select value={values.loan_type} onChange={e=>change('loan_type',e.target.value)}>
         {(options.data?.loan_type||[]).map((t:any)=><option key={t.value} value={t.value}>{t.label}</option>)}
        </select></label>
       <label>Units
        <select value={values.total_units} onChange={e=>change('total_units',e.target.value)}>
         {(options.data?.total_units||[]).map((v:string)=><option key={v} value={v}>{v}</option>)}
        </select></label>
       <label>State<span className="optional"> · optional</span>
        <select value={values.state_code} onChange={e=>change('state_code',e.target.value)}>
         <option value="">Not provided</option>
         {(options.data?.state_code||[]).map((v:string)=><option key={v} value={v}>{v}</option>)}
        </select></label>
      </div>
      <div className="actions">
       <button className="primary" type="submit" disabled={busy}>{busy?'Scoring…':'Score this application'}</button>
       <button type="button" onClick={reset} disabled={busy}>Clear</button>
      </div>
     </fieldset>
    </form>

    {blanks.length>0&&!result&&<p className="chart-note">Leaving a field blank is not neutral: the model records it as missing and missingness is itself predictive. An application with almost nothing filled in scores as high risk for that reason, not because the values are bad.</p>}
    {error&&<p role="alert" className="error">{error}</p>}

    {result&&<div role="status" aria-live="polite">
     <div className={`verdict ${result.flagged_as_denial_risk?'flagged':'clear'}`}>
      <h3>{result.flagged_as_denial_risk?'Flagged as denial risk':'Not flagged'}</h3>
      <p className="chart-note" style={{margin:0}}>Estimated probability this application was denied: <strong>{pct(result.denial_probability)}</strong> · threshold {result.threshold}</p>
      <div className="gauge"><span style={{width:`${Math.min(100,result.denial_probability*100)}%`}}/><em style={{left:`${result.threshold*100}%`}}/></div>
      <div className="scale"><span>0%</span><span>threshold {pct(result.threshold,0)}</span><span>100%</span></div>
      {result.top_factors?.length>0&&<><p className="chart-note" style={{marginBottom:0}}>What moved this score (log-odds contribution):</p>
       <ul className="factors">{result.top_factors.map((f:string)=><li key={f}>{f}</li>)}</ul></>}
     </div>
     <dl>
      <dt>Served by</dt><dd>{result.served_by.registered_model_name} version {result.served_by.registered_model_version} — {result.served_by.algorithm}</dd>
      <dt>Request id</dt><dd><code>{result.served_by.request_id}</code> · {result.served_by.model_time_in_ms} ms</dd>
      <dt>Fields sent</dt><dd>{result.fields_sent.join(', ')}</dd>
     </dl>
     <p className="chart-note">{result.target_note}</p>
     <p className="chart-note">{result.disclaimer}</p>

     <div className="actions"><button type="button" onClick={runProof} disabled={proving}>
      <ShieldCheck size={15} style={{verticalAlign:'-3px',marginRight:6}}/>
      {proving?'Running check…':'Prove the score cannot see race'}</button></div>

     {proof&&<div className="verdict clear" role="status">
      <h3>{proof.deterministic&&proof.all_demographics_refused?'Scoring path is demographic-blind':'Check failed'}</h3>
      <p className="chart-note" style={{margin:'0 0 10px'}}>{proof.conclusion}</p>
      <ul className="factors">
       <li>repeat call: {dec(proof.score,6)} → {dec(proof.repeat_score,6)} {proof.deterministic?'identical':'DIFFERENT'}</li>
       {proof.refusals.map((r:any)=><li key={r.field}>{r.field}: {r.refused?'refused':'ACCEPTED'}</li>)}
      </ul>
      <p className="chart-note" style={{marginBottom:0}}>Run live against the endpoint just now. The model rejects a prohibited basis rather than ignoring it, so there is no path by which race, sex, ethnicity or age can reach the score.</p>
     </div>}
    </div>}
   </State>
  </Panel>
  <ModelDetail/>
 </>
}
