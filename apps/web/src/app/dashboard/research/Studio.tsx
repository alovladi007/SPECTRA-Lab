'use client'
import { Tcad } from './Tcad'
import { Microscopy } from './Microscopy'
import type { MicroscopyAtlas } from './microscopyModel'
import { KnowledgeGraph } from './KnowledgeGraph'
import { Quantum, type QuantumData } from './Quantum'
import type { Exchange } from './federationModel'
import { MaterialExplorer } from './MaterialExplorer'
import { LanguageTransfer, type LanguageStudy } from './LanguageTransfer'
import type { TernaryAtlas } from './ternaryModel'
import type { Materials } from './materialModel'
import { CrystalStructure } from './CrystalStructure'
import type { StructureRecord } from './structureModel'
import { Discovery } from './Discovery'
import type { DiscoveryAtlas } from './discoveryModel'
import { PhaseCalibration } from './PhaseCalibration'
import type { Calibration } from './phaseCalibrationModel'
import { PhaseBounds } from './PhaseBounds'
import type { Alternatives } from './phaseBoundModel'
import { PhaseConcordance } from './PhaseConcordance'
import { PhaseTransfer, type PhaseTransferData } from './PhaseTransfer'
import { PhaseWitness } from './PhaseWitness'
import { PhaseTriage } from './PhaseTriage'
import type { Triage } from './phaseModel'
import { PhaseRisk } from './PhaseRisk'
import type { RiskAtlas } from './phaseRiskModel'
import type { Reports } from './Reported'
import type { TransferData } from './Transfer'
import type { Guard } from './skySensitivity'
import { SkyBench } from './Sky'
import type { Sky, LayoutTest } from './skyModel'
import { Sem, SemAudit } from './Sem'
import type { SemAtlas } from './semModel'
import { Powder, PowderCheck } from './Powder'
import type { Measurements } from './Measured'
import type { PowderData } from './powderModel'
import React, { useEffect, useState } from 'react'
import { loadTab, type Load } from './loadTab'
import {
  Radio,
  Microscope,
  Cpu,
  ChartSpline,
  ClipboardCheck,
  Activity,
  Crosshair,
  BookOpen,
  FlaskConical,
  Atom,
  Boxes,
  ChartNoAxesCombined,
  Layers3,
  Network,
  ScanLine,
  GitCompare,
  Database,
  Box,
  ScanSearch,
  Waves,
  Waypoints,
  CircuitBoard,
  Aperture,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react'
import type { Trajectory } from './Refinement'
import { Hypotheses, Proposals, Relaxation, Modes } from './Hypotheses'
import type { Boundary, Electrons } from './Validation'
import { UnitReview, Contrast, Instructions } from './UnitReview'
import type { TitleRouter } from './titleRouter'
import type { TopicResults } from './TopicBench'
import { Literature } from './Literature'
import type { Latent, Publications } from './searchTitles'
import type { FamilyCatalog, FamilyStudy } from './families'
import type { WaferStudy } from './waferStudy'
import { Overlay } from './Overlay'
import { Evidence, Card } from './Evidence'
import type { Competition } from './Competition'
import { Junction } from './Junction'
import type { Junctions } from './diodeModel'
import { Devices, DeviceLibrary } from './Devices'
import type { Confirmation, FilmGrid, ProcessStudy } from './filmGrid'
import { Film } from './Film'
import { Audit, AuditData, Hulls } from './Audit'
import type { Stability } from './dailyReview'
import type { Feedback } from './inspection'
import { Yield, Study } from './Yield'
import { Screen, LinkRow, Population, Row } from './Screen'
import { Interface } from './Interface'
import { Models, Strata } from './Models'
import type { ScreeningData } from './screening'
import type { Symmetry, Ensemble, LM, Metrics, BlindNet } from './crystal'
import type { Layer } from './stack'
import type { Optics } from './optics'
import './studio.css'

type Dataset = {
  microscopy: MicroscopyAtlas
  quantum: QuantumData
  materials: Materials
  structures: StructureRecord[]
  ternary: TernaryAtlas
  discovery: DiscoveryAtlas
  phase_alternatives: Alternatives
  phase_transfer: PhaseTransferData
  phase_calibration: Calibration
  phase_risk: RiskAtlas
  phase_triage: Triage
  sky: Sky
  sky_transfer: LayoutTest
  sky_guard: Guard
  sem: SemAtlas
  sem_audit: SemAudit
  measured: Measurements
  powder: PowderData
  powder_validation: PowderCheck
  competition: Competition
  evidence: Card[]
  trajectory: Trajectory
  devices: DeviceLibrary
  junction: Junctions
  instructions: Instructions
  lm_transfer: LanguageStudy
  contrast: Contrast
  publications: Publications
  latent: Latent
  title_router: TitleRouter
  topics: TopicResults
  boundary: Boundary
  electronic: Electrons
  proposals: Proposals
  relax: Relaxation[]
  modes: Modes
  optics: Optics
  overlay_study: WaferStudy
  film_grid: FilmGrid
  film_process: ProcessStudy
  film_confirmation: Confirmation
  secom: Study
  secom_feedback: Feedback
  secom_stability: Stability
  audit: AuditData
  hulls: Hulls
  population: Population
  families: FamilyCatalog
  family_study: FamilyStudy
  portable: Row[]
  links: LinkRow[]
  layers: Layer[]
  crystal: Metrics
  ensemble: Ensemble
  symmetry: Symmetry
  transfer: TransferData
  blind: BlindNet
  reported: Reports
  strata: Strata
  gap: LM[]
  screening: ScreeningData
  geometry: Record<string, { geometry: string; volume_ratio: number }>
}
const tabs = [
  {
    label: 'Film design',
    icon: Layers3,
    need: ['optics', 'film_grid', 'film_process', 'film_confirmation'],
  },
  {
    label: 'Crystal screen',
    icon: Atom,
    need: [
      'population',
      'portable',
      'links',
      'geometry',
      'families',
      'family_study',
    ],
  },
  { label: '2D interfaces', icon: Boxes, need: ['layers'] },
  {
    label: 'Yield review',
    icon: ChartNoAxesCombined,
    need: ['secom', 'secom_stability', 'secom_feedback'],
  },
  { label: 'Hull audit', icon: ScanLine, need: ['audit', 'hulls'] },
  {
    label: 'Models',
    icon: Network,
    need: [
      'crystal',
      'ensemble',
      'symmetry',
      'transfer',
      'reported',
      'blind',
      'strata',
      'gap',
      'screening',
      'instructions',
      'lm_transfer',
      'contrast',
    ],
  },
  {
    label: 'Hypotheses',
    icon: FlaskConical,
    need: [
      'proposals',
      'relax',
      'modes',
      'boundary',
      'electronic',
      'trajectory',
      'competition',
    ],
  },
  {
    label: 'Literature',
    icon: BookOpen,
    need: ['publications', 'latent', 'topics', 'title_router'],
  },
  { label: 'Overlay', icon: Crosshair, need: ['overlay_study'] },
  { label: 'Transistors', icon: Cpu, need: ['devices'] },
  { label: 'Diodes', icon: Activity, need: ['junction'] },
  { label: 'Evidence', icon: ClipboardCheck, need: ['evidence'] },
  {
    label: 'Diffraction',
    icon: ChartSpline,
    need: ['powder', 'powder_validation', 'measured'],
  },
  { label: 'SEM metrology', icon: Microscope, need: ['sem', 'sem_audit'] },
  { label: 'SKY130', icon: Radio, need: ['sky', 'sky_transfer', 'sky_guard'] },
  {
    label: 'Phase sensitivity',
    icon: GitCompare,
    need: [
      'phase_risk',
      'phase_triage',
      'phase_transfer',
      'phase_calibration',
      'phase_alternatives',
    ],
  },
  { label: 'Crystal structures', icon: Box, need: ['relax', 'structures'] },
  { label: 'Discovery', icon: ScanSearch, need: ['discovery'] },
  {
    label: 'Materials search',
    icon: Database,
    need: ['materials', 'structures', 'ternary'],
  },
  {
    label: 'Quantum simulation',
    icon: Waves,
    need: ['quantum', 'electronic', 'boundary'],
  },
  {
    label: 'Knowledge graph',
    icon: Waypoints,
    need: [
      'materials',
      'structures',
      'links',
      'publications',
      'reported',
      'measured',
      'junction',
      'sky',
      'sem',
      'proposals',
      'evidence',
    ],
  },
  { label: 'MOS capacitor', icon: CircuitBoard, need: [] },
  { label: 'STEM microscopy', icon: Aperture, need: ['microscopy'] },
] as const
type Area = (typeof tabs)[number]['label']
const groups = {
  'Materials and structures': [
    'Materials search',
    'Crystal structures',
    'Crystal screen',
    'Discovery',
    'Quantum simulation',
    'Hull audit',
    'Phase sensitivity',
    '2D interfaces',
  ],
  'Devices and films': [
    'Film design',
    'MOS capacitor',
    'Transistors',
    'Diodes',
    'SKY130',
  ],
  'Measurement and yield': [
    'STEM microscopy',
    'SEM metrology',
    'Diffraction',
    'Overlay',
    'Yield review',
  ],
  'Models and evidence': [
    'Models',
    'Knowledge graph',
    'Literature',
    'Hypotheses',
    'Evidence',
  ],
} satisfies Record<string, Area[]>

function areaHash(label: string) {
  return '#area=' + label.toLowerCase().replaceAll(' ', '-')
}

function ResearchNavigation({
  tab,
  select,
  offline,
}: {
  tab: number
  select: (index: number) => void
  offline: boolean
}) {
  const nav = React.useRef<HTMLElement>(null)
  const [edges, setEdges] = useState({ start: true, end: false })
  useEffect(() => {
    const el = nav.current
    if (!el) return
    const measure = () => {
      const start = el.scrollLeft < 2
      const end = el.scrollLeft + el.clientWidth >= el.scrollWidth - 2
      setEdges((old) =>
        old.start === start && old.end === end ? old : { start, end },
      )
    }
    const observer = new ResizeObserver(measure)
    observer.observe(el)
    el.addEventListener('scroll', measure, { passive: true })
    measure()
    return () => {
      el.removeEventListener('scroll', measure)
      observer.disconnect()
    }
  }, [])
  useEffect(() => {
    const el = nav.current
    const item = el?.querySelector<HTMLButtonElement>(
      'button[aria-pressed=true]',
    )
    if (!el || !item) return
    const reveal = () => {
      const x =
        item.getBoundingClientRect().left - el.getBoundingClientRect().left
      if (x < 0 || x + item.offsetWidth > el.clientWidth)
        el.scrollLeft +=
          x - Math.max(0, (el.clientWidth - item.offsetWidth) / 2)
    }
    const observer = new ResizeObserver(reveal)
    observer.observe(el)
    reveal()
    return () => observer.disconnect()
  }, [tab])
  function scroll(direction: number) {
    const el = nav.current
    if (!el) return
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    el.scrollBy({
      left: direction * el.clientWidth * 0.8,
      behavior: reduce ? 'instant' : 'smooth',
    })
  }
  return (
    <>
      <header className="sp-head">
        <div>
          <div className="sp-kicker">
            <span /> SPECTRA LAB <i /> COMPUTATIONAL RESEARCH
          </div>
          <h1>Semiconductor research studio</h1>
        </div>
        <div className="sp-nav-info">
          <span className="sp-status">
            {offline ? 'Offline edition' : 'Analysis service'}
          </span>
          <label className="sp-jump">
            Research area
            <select
              value={tab}
              onChange={(e) => select(Number(e.target.value))}
            >
              {Object.entries(groups).map(([name, labels]) => (
                <optgroup key={name} label={name}>
                  {labels.map((label) => (
                    <option
                      key={label}
                      value={tabs.findIndex((area) => area.label === label)}
                    >
                      {label}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </label>
        </div>
      </header>
      <div className="sp-rail">
        <button
          type="button"
          aria-label="Scroll to earlier research areas"
          onClick={() => scroll(-1)}
          disabled={edges.start}
        >
          <ChevronLeft size={18} />
        </button>
        <nav ref={nav} aria-label="Research areas" className="sp-tabs">
          {tabs.map(({ label, icon: Icon }, i) => (
            <button
              type="button"
              key={label}
              aria-pressed={i === tab}
              onClick={() => select(i)}
            >
              <Icon size={17} />
              {label}
            </button>
          ))}
        </nav>
        <button
          type="button"
          aria-label="Scroll to later research areas"
          onClick={() => scroll(1)}
          disabled={edges.end}
        >
          <ChevronRight size={18} />
        </button>
      </div>
    </>
  )
}

export function Studio({
  fetcher,
  offline = false,
  initialArea,
}: {
  fetcher: Load
  offline?: boolean
  initialArea?: (typeof tabs)[number]['label']
}) {
  const fallback = Math.max(
    0,
    tabs.findIndex((area) => area.label === initialArea),
  )
  const [tab, changeTab] = useState(fallback)
  const [full, setFull] = useState(false)
  useEffect(() => {
    const fromLocation = () => {
      const index = tabs.findIndex(
        (area) => areaHash(area.label) === window.location.hash,
      )
      changeTab(index < 0 ? fallback : index)
    }
    fromLocation()
    window.addEventListener('hashchange', fromLocation)
    return () => window.removeEventListener('hashchange', fromLocation)
  }, [fallback])
  const setTab = (index: number) => {
    if (!tabs[index] || tab === index) return
    // Only a public area identifier goes into history. No search, upload or session state.
    window.location.hash = areaHash(tabs[index].label)
    changeTab(index)
  }
  const [mountError, setMountError] = useState(false)
  const [cache, update] = useState<Partial<Dataset>>({}),
    [error, setError] = useState(''),
    [attempt, retry] = useState(0)
  useEffect(() => {
    let live = true
    setMountError(false)
    setFull(false)
    fetcher('/status')
      .then((result) => {
        if (live) setFull((result as { full_index: boolean }).full_index)
      })
      .catch(() => {
        if (live) setMountError(true)
      })
    return () => {
      live = false
    }
  }, [fetcher])
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    update({})
    setError('')
    loadTab(tabs[tab].need, fetcher, signal)
      .then((records) => {
        if (!signal.aborted) update(records)
      })
      .catch((e) => {
        if (signal.aborted) return
        controller.abort()
        setError(e instanceof Error ? e.message : 'Could not load data')
      })
    return () => controller.abort()
  }, [tab, attempt, fetcher])
  const [structure, setStructure] = useState<{
    id: string
    record?: StructureRecord
  }>()
  const openCell = (id: string, record?: StructureRecord) => {
    setStructure({ id, record })
    setTab(tabs.findIndex((area) => area.label === 'Crystal structures'))
  }
  const [imports, setImports] = useState<Exchange[]>([])
  const [formula, setFormula] = useState<string>()
  const goTo = (name: string) => {
    const i = tabs.findIndex((t) => t.label === name)
    if (i >= 0) setTab(i)
  }
  const [phaseView, setPhaseView] = useState('Population study')
  const ready = tabs[tab].need.every((k) => cache[k])
  const data = cache as Dataset
  return (
    <div className="sp-studio">
      <ResearchNavigation tab={tab} select={setTab} offline={offline} />
      {ready ? (
        <div key={tab} className="sp-work">
          {tab === 0 && (
            <Film
              data={data.optics}
              grid={data.film_grid}
              study={data.film_process}
              confirmation={data.film_confirmation}
            />
          )}
          {tab === 1 && mountError && (
            <p role="status" className="sp-note">
              The analysis service could not confirm the full Alexandria index.
              Search is limited to the bundled collections.
            </p>
          )}
          {tab === 1 && (
            <Screen
              catalog={data.families}
              study={data.family_study}
              pop={data.population}
              links={data.links}
              portable={data.portable}
              full={full}
              fetcher={fetcher}
              geometry={data.geometry}
            />
          )}
          {tab === 2 && <Interface data={data.layers} />}
          {tab === 3 && (
            <Yield
              data={data.secom}
              stability={data.secom_stability}
              feedback={data.secom_feedback}
            />
          )}
          {tab === 4 && <Audit audit={data.audit} hulls={data.hulls} />}
          {tab === 9 && <Devices data={data.devices} />}
          {tab === 11 && (
            <Evidence
              cards={data.evidence}
              open={(name) => {
                const i = tabs.findIndex((t) => t.label === name)
                if (i >= 0) setTab(i)
              }}
            />
          )}
          {tab === 16 && (
            <CrystalStructure
              relax={data.relax}
              structures={data.structures}
              initialId={structure?.id}
              external={structure?.record}
            />
          )}
          {tab === 17 && <Discovery data={data.discovery} />}
          {tab === 18 && (
            <MaterialExplorer
              data={data.materials}
              ternary={data.ternary}
              structures={data.structures}
              fetcher={fetcher}
              offline={offline}
              imports={imports}
              setImports={setImports}
              initialFormula={formula}
              open={openCell}
            />
          )}
          {tab === 19 && (
            <Quantum
              open={openCell}
              data={data.quantum}
              electronic={data.electronic}
              boundary={data.boundary}
            />
          )}
          {tab === 20 && (
            <KnowledgeGraph
              full={full}
              data={data}
              open={goTo}
              cell={openCell}
              compare={(formula) => {
                setFormula(formula)
                goTo('Materials search')
              }}
            />
          )}
          {tab === 21 && <Tcad />}
          {tab === 22 && <Microscopy data={data.microscopy} />}
          {tab === 15 && (
            <>
              <div
                className="sp-segment"
                role="group"
                aria-label="Phase study"
                style={{ flexWrap: 'wrap', maxWidth: '100%' }}
              >
                {[
                  'Population study',
                  'Conflict prediction',
                  'Eligible cohorts',
                  'Calibration',
                  'Window transfer',
                  'Gap ordering',
                  'Mixture bounds',
                ].map((name) => (
                  <button
                    key={name}
                    aria-pressed={phaseView === name}
                    onClick={() => setPhaseView(name)}
                  >
                    {name}
                  </button>
                ))}
              </div>
              {phaseView === 'Mixture bounds' ? (
                <PhaseBounds
                  data={data.phase_triage}
                  archive={data.phase_alternatives}
                  credit={data.phase_risk.credit}
                />
              ) : phaseView === 'Gap ordering' ? (
                <PhaseConcordance fetcher={fetcher} />
              ) : phaseView === 'Calibration' ? (
                <PhaseCalibration
                  fit={data.phase_calibration}
                  study={data.phase_transfer}
                />
              ) : phaseView === 'Eligible cohorts' ? (
                <PhaseTransfer data={data.phase_transfer} />
              ) : phaseView === 'Window transfer' ? (
                <PhaseWitness
                  data={data.phase_triage}
                  credit={data.phase_risk.credit}
                />
              ) : phaseView === 'Conflict prediction' ? (
                <PhaseTriage
                  data={data.phase_triage}
                  credit={data.phase_risk.credit}
                />
              ) : (
                <PhaseRisk data={data.phase_risk} />
              )}
            </>
          )}
          {tab === 14 && (
            <SkyBench
              study={data.sky_transfer}
              guard={data.sky_guard}
              data={data.sky}
              offline={offline}
              fetcher={fetcher}
            />
          )}
          {tab === 13 && <Sem data={data.sem} audit={data.sem_audit} />}
          {tab === 12 && (
            <Powder
              measurements={data.measured}
              data={data.powder}
              check={data.powder_validation}
            />
          )}
          {tab === 10 && <Junction data={data.junction} />}
          {tab === 8 && <Overlay study={data.overlay_study} />}
          {tab === 7 && (
            <Literature
              data={data.publications}
              model={data.latent}
              topics={data.topics}
              router={data.title_router}
            />
          )}
          {tab === 6 && (
            <Hypotheses
              competition={data.competition}
              trajectory={data.trajectory}
              data={data.proposals}
              runs={data.relax}
              modes={data.modes}
              boundary={data.boundary}
              electronic={data.electronic}
            />
          )}
          {tab === 5 && (
            <>
              <Models
                report={data.crystal}
                net={data.ensemble}
                symmetry={data.symmetry}
                transfer={data.transfer}
                blind={data.blind}
                reported={data.reported}
                lms={data.gap}
                screening={data.screening}
                strata={data.strata}
              />
              <LanguageTransfer study={data.lm_transfer} />
              <UnitReview source={data.instructions} data={data.contrast} />
            </>
          )}
        </div>
      ) : error ? (
        <section className="sp-panel" role="alert">
          {error}{' '}
          <button className="sp-link" onClick={() => retry(attempt + 1)}>
            Retry
          </button>
        </section>
      ) : (
        <section className="sp-panel" role="status">
          Loading {tabs[tab].label.toLowerCase()}…
        </section>
      )}
      <footer>
        Research use · Calculations and historical benchmarks only · No
        equipment commands
      </footer>
    </div>
  )
}
