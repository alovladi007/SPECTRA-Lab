'use client'
import React, { useEffect, useState } from 'react'
import {
  Cpu,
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
} from 'lucide-react'
import type { Trajectory } from './Refinement'
import { Hypotheses, Proposals, Relaxation, Modes } from './Hypotheses'
import type { Boundary, Electrons } from './Validation'
import { Literature } from './Literature'
import type { Latent, Publications } from './searchTitles'
import { Overlay } from './Overlay'
import { Evidence, Card } from './Evidence'
import type { Competition } from './Competition'
import { Junction } from './Junction'
import type { Junctions } from './diodeModel'
import { Devices, DeviceLibrary } from './Devices'
import { Film } from './Film'
import { Audit, AuditData, Hulls } from './Audit'
import { Yield, Study } from './Yield'
import { Screen, LinkRow, Population, Row } from './Screen'
import { Interface } from './Interface'
import { Models, Strata } from './Models'
import type { Ensemble, LM, Metrics } from './crystal'
import type { Layer } from './stack'
import type { Optics } from './optics'
import './studio.css'

type Dataset = {
  competition: Competition
  evidence: Card[]
  trajectory: Trajectory
  devices: DeviceLibrary
  junction: Junctions
  publications: Publications
  latent: Latent
  boundary: Boundary
  electronic: Electrons
  proposals: Proposals
  relax: Relaxation[]
  modes: Modes
  optics: Optics
  secom: Study
  audit: AuditData
  hulls: Hulls
  population: Population
  portable: Row[]
  links: LinkRow[]
  layers: Layer[]
  crystal: Metrics
  ensemble: Ensemble
  strata: Strata
  gap: LM[]
  geometry: Record<string, { geometry: string; volume_ratio: number }>
}
type Load = (url: string, body?: unknown) => Promise<unknown>
const tabs = [
  { label: 'Film design', icon: Layers3, need: ['optics'] },
  {
    label: 'Crystal screen',
    icon: Atom,
    need: ['population', 'portable', 'links', 'geometry'],
  },
  { label: '2D interfaces', icon: Boxes, need: ['layers'] },
  { label: 'Yield review', icon: ChartNoAxesCombined, need: ['secom'] },
  { label: 'Hull audit', icon: ScanLine, need: ['audit', 'hulls'] },
  {
    label: 'Models',
    icon: Network,
    need: ['crystal', 'ensemble', 'strata', 'gap'],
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
  { label: 'Literature', icon: BookOpen, need: ['publications', 'latent'] },
  { label: 'Overlay', icon: Crosshair, need: [] },
  { label: 'Transistors', icon: Cpu, need: ['devices'] },
  { label: 'Diodes', icon: Activity, need: ['junction'] },
  { label: 'Evidence', icon: ClipboardCheck, need: ['evidence'] },
] as const
export function Studio({
  fetcher,
  offline = false,
}: {
  fetcher: Load
  offline?: boolean
}) {
  const [tab, setTab] = useState(0),
    [full, setFull] = useState(false)
  const [cache, update] = useState<Partial<Dataset>>({}),
    [error, setError] = useState(''),
    [attempt, retry] = useState(0)
  useEffect(() => {
    let live = true
    fetcher('/status')
      .then((result) => {
        if (live) setFull((result as { full_index: boolean }).full_index)
      })
      .catch(() => {
        if (live) setFull(false)
      })
    return () => {
      live = false
    }
  }, [fetcher])
  useEffect(() => {
    let live = true
    setError('')
    const missing = tabs[tab].need.filter((k) => !cache[k])
    if (missing.length)
      Promise.all(
        missing.map(async (k) => [k, await fetcher('/atlas/' + k)] as const),
      )
        .then((entries) => {
          if (live) update((c) => ({ ...c, ...Object.fromEntries(entries) }))
        })
        .catch((e) => {
          if (live)
            setError(e instanceof Error ? e.message : 'Could not load data')
        })
    return () => {
      live = false
    }
  }, [tab, cache, attempt, fetcher])
  const ready = tabs[tab].need.every((k) => cache[k])
  const data = cache as Dataset
  return (
    <div className="sp-studio">
      <header className="sp-head">
        <div>
          <div className="sp-kicker">
            <span /> SPECTRA LAB <i /> COMPUTATIONAL RESEARCH
          </div>
          <h1>Semiconductor research studio</h1>
        </div>
        <span className="sp-status">
          {offline ? 'Offline edition' : 'Analysis service'}
        </span>
      </header>
      <nav aria-label="Research areas" className="sp-tabs">
        {tabs.map(({ label, icon: Icon }, i) => (
          <button key={i} aria-pressed={i === tab} onClick={() => setTab(i)}>
            <Icon size={17} />
            {label}
          </button>
        ))}
      </nav>
      {ready ? (
        <div key={tab} className="sp-work">
          {tab === 0 && <Film data={data.optics} />}
          {tab === 1 && (
            <Screen
              pop={data.population}
              links={data.links}
              portable={data.portable}
              full={full}
              fetcher={fetcher}
              geometry={data.geometry}
            />
          )}
          {tab === 2 && <Interface data={data.layers} />}
          {tab === 3 && <Yield data={data.secom} />}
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
          {tab === 10 && <Junction data={data.junction} />}
          {tab === 8 && <Overlay />}
          {tab === 7 && (
            <Literature data={data.publications} model={data.latent} />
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
            <Models
              report={data.crystal}
              net={data.ensemble}
              lms={data.gap}
              strata={data.strata}
            />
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
