import { useEffect, useMemo, useState } from 'react'
import { Activity, AlertCircle, ArrowDownRight, ArrowUpRight, BadgeCheck, Banknote, Bell, Bot, BrainCircuit, Check, ChevronDown, CircleHelp, ClipboardList, Clock3, FileSearch, Fingerprint, Gauge, LayoutDashboard, Menu, MessageSquareText, Plus, RefreshCw, Search, Send, Shield, ShieldAlert, ShieldCheck, SlidersHorizontal, Sparkles, UserRound, Users, WalletCards, X } from 'lucide-react'
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

type AnyObj = Record<string, any>
const API = (import.meta.env.VITE_API_URL || 'https://disputeiq-api-qqhn.onrender.com').replace(/\/$/, '')
const nav = [
  { id: 'Overview', icon: LayoutDashboard }, { id: 'Dispute cases', icon: ClipboardList },
  { id: 'Agent activity', icon: Bot }, { id: 'Risk insights', icon: BrainCircuit }, { id: 'Explainability', icon: FileSearch },
]
const trend = [{day:'Mon',cases:18},{day:'Tue',cases:24},{day:'Wed',cases:20},{day:'Thu',cases:31},{day:'Fri',cases:27},{day:'Sat',cases:35},{day:'Sun',cases:29}]
const money = (n: any) => typeof n === 'number' ? new Intl.NumberFormat('en-GB',{style:'currency',currency:'GBP'}).format(n) : '—'
const titleCase = (s: string) => s?.replaceAll('_',' ').toLowerCase().replace(/\b\w/g, x => x.toUpperCase()) || '—'

export default function App() {
  const [page,setPage] = useState('Overview')
  const [health,setHealth] = useState<AnyObj|null>(null)
  const [dashboard,setDashboard] = useState<AnyObj|null>(null)
  const [samples,setSamples] = useState<AnyObj[]>([])
  const [complaint,setComplaint] = useState('')
  const [accountHint,setAccountHint] = useState('')
  const [caseData,setCaseData] = useState<AnyObj|null>(null)
  const [loading,setLoading] = useState(false)
  const [error,setError] = useState('')
  const [menuOpen,setMenuOpen] = useState(false)
  const [query,setQuery] = useState('')
  const [review,setReview] = useState('Pending officer review')
  const [notice,setNotice] = useState('')

  async function refresh() {
    try {
      const [h,d,s] = await Promise.all([fetch(`${API}/health`),fetch(`${API}/dashboard`),fetch(`${API}/samples`)])
      if (!h.ok || !d.ok || !s.ok) throw new Error('API is not ready')
      setHealth(await h.json()); setDashboard(await d.json()); setSamples((await s.json()).samples)
    } catch { setHealth(null); setDashboard(null) }
  }
  useEffect(()=>{refresh(); const t=setInterval(refresh,15000); return ()=>clearInterval(t)},[])

  async function analyse(text = complaint) {
    if (text.trim().length < 10) { setError('Enter a complaint with at least 10 characters.'); return }
    setLoading(true); setError(''); setNotice(''); setReview('Pending officer review')
    try {
      const response = await fetch(`${API}/analyse`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({complaint:text,account_hint:accountHint})})
      const body = await response.json()
      if (!response.ok) throw new Error(body.detail || 'Analysis failed')
      setCaseData(body); setPage('Dispute cases')
    } catch(e:any) { setError(e.message || 'Unable to connect to the DisputeIQ API.') }
    finally { setLoading(false) }
  }

  const intake = caseData?.a1 || {}, evidence = caseData?.a2 || {}, txn = evidence?.txn || {}, fraud = caseData?.a4 || {}, aml = caseData?.a5 || {}, xai = caseData?.a6 || {}
  const agents = [
    ['Dispute understanding', 'Extracts complaint facts', intake?.extraction_method || 'Rules / LLM'],
    ['Transaction evidence', 'Retrieves ledger records', evidence?.found ? 'Matched' : 'No match'],
    ['Policy reasoning', 'Checks operational rules', caseData?.a3?.level || '—'],
    ['Fraud prediction', 'ML triage indicator', fraud?.level || '—'],
    ['AML pattern analysis', 'Anomaly / pattern indicators', aml?.level || '—'],
    ['Explainability', 'Evidence-linked rationale', xai?.agent || 'XAI'],
    ['Case synthesis', 'Officer-facing summary', caseData?.a7?.method || '—'],
  ]
  const filteredSamples = useMemo(()=>samples.filter(s=>`${s.name} ${s.complaint}`.toLowerCase().includes(query.toLowerCase())),[samples,query])

  return <div className="app-shell">
    <aside className={`sidebar ${menuOpen?'open':''}`}>
      <div className="brand"><div className="brand-mark"><ShieldCheck size={21}/></div><div><strong>DisputeIQ</strong><span>INTELLIGENCE PLATFORM</span></div><button className="mobile-close" onClick={()=>setMenuOpen(false)}><X size={18}/></button></div>
      <div className="workspace-label">WORKSPACE</div>
      <nav>{nav.map(item=><button key={item.id} className={`nav-item ${page===item.id?'active':''}`} onClick={()=>{setPage(item.id);setMenuOpen(false)}}><item.icon size={18}/><span>{item.id}</span>{item.id==='Dispute cases'&&caseData&&<i className="nav-dot"/>}</button>)}</nav>
      <div className="side-spacer"/>
      <div className="side-help"><div className="help-icon"><CircleHelp size={18}/></div><strong>Need a hand?</strong><p>Explore the agent workflow and case evidence.</p><button onClick={()=>setPage('Agent activity')}>View agent guide <ArrowUpRight size={14}/></button></div>
      <div className="profile"><div className="avatar">RO</div><div><strong>Risk Operations</strong><span>Demo workspace</span></div><ChevronDown size={16}/></div>
    </aside>
    {menuOpen&&<div className="scrim" onClick={()=>setMenuOpen(false)}/>}
    <main className="main-area">
      <header className="topbar"><button className="mobile-menu" onClick={()=>setMenuOpen(true)}><Menu/></button><div className="breadcrumb">Workspace <span>/</span> <strong>{page}</strong></div><div className="top-actions"><div className={`api-pill ${health?'online':'offline'}`}><i/>{health?'API connected':'API disconnected'}</div><button className="icon-button" title="Refresh data" onClick={refresh}><RefreshCw size={17}/></button><button className="icon-button notification" title="Notifications"><Bell size={18}/><i/></button><div className="top-avatar">RO</div></div></header>
      <div className="content">
        {page==='Overview'&&<>
          <div className="page-heading"><div><div className="eyebrow">OPERATIONS CENTRE</div><h1>Good morning, team <span>✦</span></h1><p>Monitor disputes, review agent findings and keep decisions explainable.</p></div><button className="primary-btn" onClick={()=>{setPage('Dispute cases');setCaseData(null)}}><Plus size={17}/> New investigation</button></div>
          {!health&&<div className="warning-banner"><AlertCircle size={18}/><div><strong>Backend connection unavailable</strong><span>Start the FastAPI server using the setup instructions to load live dashboard data.</span></div><button onClick={refresh}>Retry</button></div>}
          <div className="stat-grid">
            <Stat icon={<WalletCards/>} label="Transactions indexed" value={dashboard?.total_transactions?.toLocaleString()||'—'} change="Synthetic demo ledger" tone="blue"/>
            <Stat icon={<Users/>} label="Accounts covered" value={dashboard?.accounts?.toLocaleString()||'—'} change="Unique account records" tone="violet"/>
            <Stat icon={<ShieldAlert/>} label="Exceptional statuses" value={dashboard?.exceptional_statuses?.toLocaleString()||'—'} change="Requires contextual review" tone="amber"/>
            <Stat icon={<Activity/>} label="Specialist agents" value="7" change="Independent agent roles" tone="green"/>
          </div>
          <div className="dashboard-grid"><section className="panel chart-panel"><div className="panel-head"><div><h3>Case activity</h3><p>Illustrative weekly activity trend</p></div><span className="period-tag">Last 7 days <ChevronDown size={13}/></span></div><div className="chart-legend"><i/> Cases reviewed <span>Illustrative data</span></div><div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><AreaChart data={trend} margin={{top:8,right:8,left:-20,bottom:0}}><defs><linearGradient id="caseFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#3979d8" stopOpacity={0.18}/><stop offset="100%" stopColor="#3979d8" stopOpacity={0}/></linearGradient></defs><CartesianGrid stroke="#edf1f6" vertical={false}/><XAxis dataKey="day" axisLine={false} tickLine={false} tick={{fill:'#8b96a8',fontSize:12}}/><YAxis axisLine={false} tickLine={false} tick={{fill:'#8b96a8',fontSize:11}}/><Tooltip contentStyle={{border:'1px solid #e8edf4',borderRadius:10,boxShadow:'0 8px 24px #1e365014'}}/><Area type="monotone" dataKey="cases" stroke="#3979d8" strokeWidth={2.5} fill="url(#caseFill)"/></AreaChart></ResponsiveContainer></div></section>
            <section className="panel model-panel"><div className="panel-head"><div><h3>System health</h3><p>Model and service availability</p></div><span className={`health-tag ${health?'good':'bad'}`}><i/>{health?'Operational':'Offline'}</span></div><HealthRow label="Transaction dataset" status={health?'Loaded':'Unavailable'} good={!!health}/><HealthRow label="Fraud ML model" status={health?.models?.ml?'Loaded':'Unavailable'} good={!!health?.models?.ml}/><HealthRow label="AML anomaly model" status={health?.models?.anomaly?'Loaded':'Unavailable'} good={!!health?.models?.anomaly}/><HealthRow label="Qwen language model" status={health?.models?.llm?'Loaded':'Rules fallback'} good={!!health?.models?.llm}/><div className="model-note"><Shield size={15}/> Scores are triage indicators, not proof of fraud or money laundering.</div></section></div>
          <section className="panel sample-panel"><div className="panel-head"><div><h3>Start with a sample case</h3><p>Try a known scenario from the synthetic demonstration dataset.</p></div><span className="sample-count">{samples.length} scenarios</span></div><div className="sample-grid">{samples.map((s,i)=><button className="sample-card" key={s.name} onClick={()=>{setComplaint(s.complaint);analyse(s.complaint)}}><div className={`sample-icon s${i}`}><FileSearch size={18}/></div><div><strong>{s.name}</strong><span>{s.complaint}</span></div><ArrowUpRight size={16}/></button>)}</div></section>
        </>}
        {page==='Dispute cases'&&<>
          <div className="page-heading"><div><div className="eyebrow">CASE WORKSPACE</div><h1>Dispute investigation</h1><p>Submit a complaint and inspect the evidence assembled by the specialist agents.</p></div><span className="secure-label"><ShieldCheck size={15}/> Human oversight enabled</span></div>
          <div className="case-layout"><section className="panel intake-panel"><div className="panel-head"><div><h3>New case analysis</h3><p>Enter the customer's complaint in their own words.</p></div><span className="step-tag">01 / INTAKE</span></div><label className="field-label">Customer complaint <span>Required</span></label><textarea value={complaint} onChange={e=>setComplaint(e.target.value)} placeholder="Example: I was charged twice for withdrawing £200 at the ATM on 14/10/2026. Account ACC1001." rows={5}/><label className="field-label">Account hint <small>Optional — only use if supplied separately</small></label><input className="text-input" value={accountHint} onChange={e=>setAccountHint(e.target.value)} placeholder="e.g. ACC1001"/><div className="form-foot"><span><Shield size={14}/> Demo data only. Do not enter real customer information.</span><button className="primary-btn" disabled={loading} onClick={()=>analyse()}>{loading?<><span className="spinner"/> Analysing…</>:<>Analyse complaint <Send size={15}/></>}</button></div>{error&&<div className="inline-error"><AlertCircle size={15}/>{error}</div>}<div className="sample-picker"><strong>Or use a test scenario</strong>{samples.map(s=><button key={s.name} onClick={()=>{setComplaint(s.complaint);setError('')}}>{s.name}</button>)}</div></section>
          <section className="panel guidance-panel"><div className="guidance-icon"><Sparkles size={19}/></div><h3>How the investigation works</h3><p>DisputeIQ coordinates seven specialist agents. Each contributes a separate evidence artefact to support an officer's review.</p><div className="mini-steps"><MiniStep n="1" title="Understand" desc="Extract complaint facts"/><MiniStep n="2" title="Investigate" desc="Retrieve ledger evidence"/><MiniStep n="3" title="Assess" desc="Policy, ML and AML signals"/><MiniStep n="4" title="Explain" desc="Trace reasons and handoffs"/></div><div className="human-note"><ShieldCheck size={17}/><span><strong>Officer remains in control</strong> The system does not execute refunds, reject claims or freeze accounts.</span></div></section></div>
          {caseData&&<CaseResult data={caseData} review={review} setReview={setReview} notice={notice} setNotice={setNotice}/>}
        </>}
        {page==='Agent activity'&&<><div className="page-heading"><div><div className="eyebrow">MULTI-AGENT ORCHESTRATION</div><h1>Agent activity</h1><p>Seven specialist roles contribute independent findings to a shared case context.</p></div></div><section className="panel"><div className="panel-head"><div><h3>Agent architecture</h3><p>{caseData?'Latest case execution':'Roles available in the current backend'}</p></div><span className="step-tag">7 SPECIALISTS</span></div><div className="agent-list">{agents.map((a,i)=><div className="agent-row" key={a[0]}><div className="agent-number">0{i+1}</div><div className="agent-main"><strong>{a[0]}</strong><span>{a[1]}</span></div><span className="agent-output">{caseData?a[2]:'Awaiting case'}</span><span className={`agent-state ${caseData?'done':''}`}>{caseData?'Output received':'Ready'}</span></div>)}</div></section></>}
        {page==='Risk insights'&&<><div className="page-heading"><div><div className="eyebrow">MODEL MONITORING</div><h1>Risk insights</h1><p>Review fraud and AML indicators as triage signals, not adjudicated findings.</p></div></div><div className="stat-grid"><Stat icon={<Fingerprint/>} label="Fraud model" value={health?.models?.ml?'Loaded':'Unavailable'} change="Random Forest · synthetic proxy labels" tone="blue"/><Stat icon={<BrainCircuit/>} label="AML model" value={health?.models?.anomaly?'Loaded':'Unavailable'} change="Isolation Forest · anomaly indicator" tone="violet"/><Stat icon={<ShieldCheck/>} label="Decision authority" value="Human" change="No automated financial actions" tone="green"/></div><div className="dashboard-grid"><section className="panel"><h3>Latest case risk outputs</h3>{caseData?<><RiskMeter label="Fraud proxy score" score={fraud.score}/><RiskMeter label="AML pattern score" score={aml.score}/><p className="muted small">Fraud score: {fraud.label_caveat||'Synthetic proxy-risk score; not a real-world fraud probability.'}</p><p className="muted small">AML: {aml.caveat||'Anomaly indicators are not evidence of a crime.'}</p></>:<EmptyState text="Run a case analysis to view its model outputs."/>}</section><section className="panel"><h3>Interpretation guardrails</h3><Guardrail title="Fraud model" text="The Random Forest was trained on synthetic weak heuristic labels, not confirmed fraud outcomes."/><Guardrail title="AML pattern agent" text="Isolation Forest and pattern flags identify unusual activity for review; they do not establish money laundering."/><Guardrail title="Human decision" text="A matched transaction or low risk score cannot independently disprove a customer's complaint."/></section></div></>}
        {page==='Explainability'&&<><div className="page-heading"><div><div className="eyebrow">TRANSPARENCY & TRACEABILITY</div><h1>Explainability</h1><p>Inspect the evidence and reasoning behind the latest recommendation.</p></div></div>{caseData?<><section className="panel"><div className="panel-head"><div><h3>Case explanation</h3><p>Evidence-backed findings returned by the XAI agent</p></div><span className="health-tag good">Trace available</span></div><div className="explain-list">{(xai.local_evidence||[]).map((r:AnyObj,i:number)=><div className="explain-row" key={i}><span className="source-chip">{titleCase(r.source)}</span><p>{r.finding}</p></div>)}</div></section><section className="panel"><h3>Known limitations</h3>{(xai.limitations||[]).map((v:string,i:number)=><Guardrail key={i} title={`Limitation ${i+1}`} text={v}/>)}<p className="muted small">{xai.confidence_note}</p></section></>:<section className="panel"><EmptyState text="Run a case analysis to inspect its explainability report."/></section>}</>}
      </div>
      <footer className="footer"><span>© 2026 DisputeIQ · MSc Intelligent Systems demonstrator</span><span><i/> Synthetic data environment <b>•</b> Decision support only</span></footer>
    </main>
  </div>
}

function Stat({icon,label,value,change,tone}:{icon:React.ReactNode,label:string,value:string,change:string,tone:string}){return <div className="stat-card"><div className={`stat-icon ${tone}`}>{icon}</div><div className="stat-label">{label}</div><div className="stat-value">{value}</div><div className="stat-change">{change}</div></div>}
function HealthRow({label,status,good}:{label:string,status:string,good:boolean}){return <div className="health-row"><span>{label}</span><span className={good?'text-good':'text-muted'}><i/>{status}</span></div>}
function MiniStep({n,title,desc}:{n:string,title:string,desc:string}){return <div className="mini-step"><b>{n}</b><div><strong>{title}</strong><span>{desc}</span></div></div>}
function EmptyState({text}:{text:string}){return <div className="empty-state"><div><FileSearch size={23}/></div><p>{text}</p></div>}
function Guardrail({title,text}:{title:string,text:string}){return <div className="guardrail"><Shield size={16}/><div><strong>{title}</strong><p>{text}</p></div></div>}
function RiskMeter({label,score}:{label:string,score:any}){const n=typeof score==='number'?score:0;return <div className="risk-meter"><div><strong>{label}</strong><b>{typeof score==='number'?`${Math.round(n*100)}%`:'Unavailable'}</b></div><div className="meter-track"><i style={{width:`${Math.max(0,Math.min(100,n*100))}%`}}/></div></div>}
function CaseResult({data,review,setReview,notice,setNotice}:{data:AnyObj,review:string,setReview:(s:string)=>void,notice:string,setNotice:(s:string)=>void}){
 const a=data.a1||{}, e=data.a2||{}, t=e.txn||{}, f=data.a4||{}, m=data.a5||{}, x=data.a6||{}, suggestion=data.suggested||'Review required'
 const evidenceIds=[t.txn_id,...(e.duplicates||[])].filter(Boolean)
 return <div className="result-stack"><div className="result-heading"><div><div className="eyebrow">ANALYSIS RESULT</div><h2>Investigation findings</h2></div><span className="health-tag good"><BadgeCheck size={14}/> Analysis complete</span></div>
 <div className="recommendation-card"><div className="recommendation-icon"><ShieldAlert size={21}/></div><div className="recommendation-copy"><span>SYSTEM RECOMMENDATION</span><h3>{suggestion}</h3><p>{data.a7?.summary||'Evidence-based case summary unavailable.'}</p></div><span className="review-pill"><Clock3 size={13}/> Human review required</span></div>
 <div className="result-grid"><section className="panel"><div className="panel-head"><div><h3>Complaint understanding</h3><p>Validated intake fields</p></div></div><div className="detail-grid"><Detail label="Dispute type" value={a.dispute_type}/><Detail label="Amount" value={money(a.amount)}/><Detail label="Date" value={a.date}/><Detail label="Account" value={a.account}/><Detail label="Customer-stated channel" value={a.channel}/><Detail label="Extraction method" value={a.extraction_method}/></div></section><section className="panel"><div className="panel-head"><div><h3>Transaction evidence</h3><p>Retrieved ledger record</p></div><span className={`health-tag ${e.found?'good':'bad'}`}>{e.found?'Matched':'Not found'}</span></div>{e.found?<><div className="transaction-highlight"><span>PRIMARY MATCH</span><strong>{t.txn_id}</strong><b>{money(Number(t.amount))}</b></div><div className="detail-grid"><Detail label="Timestamp" value={String(t.timestamp||'').replace('T',' ')}/><Detail label="Transaction type" value={titleCase(t.type)}/><Detail label="Channel" value={t.channel}/><Detail label="Bank status" value={titleCase(t.status)}/><Detail label="Old balance" value={money(Number(t.old_balance))}/><Detail label="New balance" value={money(Number(t.new_balance))}/></div>{(e.duplicates||[]).length>0&&<div className="duplicate-note"><AlertCircle size={15}/> Potential related records: {(e.duplicates||[]).join(', ')}</div>}</>:<EmptyState text="No close transaction match. Request further information."/>}</section></div>
 <div className="result-grid"><section className="panel"><h3>Agent findings</h3><div className="finding-row"><span>Fraud proxy score</span><strong>{typeof f.score==='number'?`${(f.score*100).toFixed(1)}%`:'—'} <em>{f.level||'unknown'}</em></strong></div><div className="finding-row"><span>AML pattern score</span><strong>{typeof m.score==='number'?`${(m.score*100).toFixed(1)}%`:'—'} <em>{m.level||'unknown'}</em></strong></div><div className="finding-row"><span>Policy assessment</span><strong>{data.a3?.level||'—'}</strong></div><div className="finding-row"><span>Evidence references</span><strong>{evidenceIds.join(', ')||'None'}</strong></div><div className="caveat-box">Model outputs are synthetic-data triage indicators. They are not proof of fraud or money laundering.</div></section><section className="panel"><h3>Decision rationale</h3><ul className="reason-list">{(data.reasons||[]).map((r:string,i:number)=><li key={i}><Check size={15}/>{r}</li>)}</ul></section></div>
 <section className="panel officer-panel"><div className="panel-head"><div><h3>Officer review</h3><p>Record a review status for this demonstration session. This does not trigger a financial action.</p></div><span className="secure-label"><UserRound size={14}/> Human authority</span></div><div className="officer-controls"><select value={review} onChange={e=>setReview(e.target.value)}><option>Pending officer review</option><option>Reviewed — further investigation required</option><option>Reviewed — information provided</option><option>Reviewed — escalated to specialist team</option></select><button className="secondary-btn" onClick={()=>setNotice(`Review status recorded locally for this session: ${review}. No refund or account action was performed.`)}><Check size={15}/> Record review status</button></div>{notice&&<div className="success-note"><BadgeCheck size={15}/>{notice}</div>}</section>
 </div>
}
function Detail({label,value}:{label:string,value:any}){return <div className="detail-item"><span>{label}</span><strong>{value===undefined||value===null||value===''?'—':String(value)}</strong></div>}
