import { useApi, pct, num, dec } from '../lib/api'
import { Panel, Stat, State, Notice } from '../components/UI'


function Headline(){
 const headline=useApi('model/headline')
 const d=headline.data
 return <State request={headline}>
  {d&&<><div className="stats">
   <Stat label="Separation (ROC-AUC)" value={dec(d.champion?.roc_auc)} note={`LightGBM on the ${d.holdout_year} holdout`}/>
   <Stat label="Precision-recall (AUC-PR)" value={dec(d.champion?.auc_pr)} note={`Baseline logistic regression ${dec(d.baseline?.auc_pr)}`}/>
   <Stat label="Operating threshold" value={String(d.champion?.threshold ?? '—')} note="Score at or above this is flagged as denial risk"/>
   <Stat label="Training rows" value={num(d.training_rows?.lightgbm_tuned)} note="2021–2023 applications, every row"/>
  </div>
  <p className="body-copy">The tuned LightGBM beats the logistic baseline on every measure. It is a tool for deciding which applications to look at first — not a replacement for underwriting, and not a judgement about any individual.</p>
  <details><summary>Why it can only go so far</summary>
   <p className="chart-note">{d.headline}</p>
   <p className="chart-note">Public HMDA data has no credit score, assets, reserves or employment history — the things an underwriter relies on most. Any model built on this data is bounded by that, which is why it is used for prioritising review rather than deciding outcomes.</p>
   <p className="chart-note">{d.target_note}</p></details>
  {d.caveat&&<Notice>{d.caveat}</Notice>}</>}
 </State>
}

/** AUC answers "how well does it rank?"; a reviewer asks "what do I find if I
 *  can only look at 1% of files?". That is the number worth leading with. */
function Capacity(){
 const capacity=useApi('capacity')
 const d=capacity.data
 const top=(d?.rows||[])[0]
 return <Panel title="What the model is actually useful for"
   subtitle="Capture and precision at realistic review capacities, against random sampling.">
  <State request={capacity}>
   {d&&<>
   <p className="body-copy">Nobody reviews every application. The question that matters is: <strong>if you can only look at some of them, which ones should you look at?</strong> That is what this model is for — it sorts applications by risk so the ones most likely to be denied come first.</p>
   {top&&<p className="body-copy">Review the riskiest <strong>{Math.round(top.capacity*100)}%</strong> — that is {num(top.reviews)} of {num(d.population)} applications — and <strong>{pct(top.queue_precision,0)} of what you open is a real denial</strong>. Pick the same number at random and you would find about {top.lift_vs_random?dec(top.lift_vs_random,0):'—'}× fewer.</p>}
   {top&&<div className="stats">
     <Stat label="If you review this share" value={`${Math.round(top.capacity*100)}%`} note={`${num(top.reviews)} applications`}/>
     <Stat label="…this much is a real denial" value={pct(top.queue_precision,0)} note="Out of everything you open"/>
     <Stat label="…compared with random" value={`${dec(top.lift_vs_random,1)}× better`} note="Real denials found for the same effort"/>
     <Stat label="Denials overall" value={pct(d.prevalence,1)} note={`${num(d.denials)} of ${num(d.population)} applications`}/>
   </div>}
   <div className="table-wrap"><table>
    <thead><tr><th>If you review…</th><th>That many applications</th><th>You catch this share of all denials</th><th>And this much of what you open is a real denial</th><th>Better than random by</th></tr></thead>
    <tbody>{(d.rows||[]).map((r:any)=><tr key={r.capacity}>
     <td><strong>{Math.round(r.capacity*100)}% of applications</strong></td>
     <td>{num(r.reviews)}</td><td>{pct(r.capture_rate,1)}</td>
     <td>{pct(r.queue_precision,1)}</td><td>{dec(r.lift_vs_random,1)}×</td></tr>)}
    </tbody></table></div>
   <p className="chart-note">The trade-off runs down the table: review more and you catch more denials, but a larger share of what you open turns out to be fine. Where to stop is a business decision about reviewer time, not a property of the model.</p>
   <details><summary>How the cut-off was chosen</summary><p className="chart-note">The operating threshold of {d.threshold} was selected on the 2024 validation data by balancing missed denials against wasted reviews equally. If a missed denial costs more than a wasted review, the threshold should move.</p></details>
   </>}
  </State>
 </Panel>
}

export function Overview(){
 // Capacity first: what reviewing 5% of applications buys you is a staffing
 // decision anyone in the room can act on. ROC-AUC is the evidence behind it,
 // not the headline - it measures ranking, which is not what a lender asks.
 return <><Capacity/><Headline/></>
}
