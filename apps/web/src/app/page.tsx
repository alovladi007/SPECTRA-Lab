'use client'

/**
 * Public landing page (marketing v3 — light industrial catalog).
 *
 * Section rhythm: hero with module panel · stats band · disciplines ·
 * catalogue · selected methods · SPC feature · numbered commitments ·
 * applications · CTA. Copy policy unchanged: every figure is verifiable
 * in this repository; no invented customers, logos, or testimonials.
 * The dark SPC/wafer panels are the actual product's instrument styling,
 * framed here like screenshots.
 */

import Link from 'next/link'
import {
  Activity, Atom, Beaker, ClipboardCheck, Cpu, FlaskConical, Layers,
  LineChart, Microscope, ShieldCheck, Waves, Zap,
} from 'lucide-react'
import { PageShell, SectionHead } from '@/components/marketing/Shell'
import { AuditStrip, SPCChart } from '@/components/marketing/visuals'

const FAMILIES: Array<{ icon: React.ComponentType<{ className?: string }>; name: string; count: string }> = [
  { icon: Zap, name: 'Electrical methods', count: '10' },
  { icon: Waves, name: 'Optical methods', count: '5' },
  { icon: Microscope, name: 'Structural methods', count: '6' },
  { icon: Atom, name: 'Chemical methods', count: '6' },
  { icon: Layers, name: 'Process modules', count: '7' },
]

const STATS = [
  ['200', 'API endpoints, audited live'],
  ['~965', 'Backend tests gating CI'],
  ['91', 'Tables under row-level security'],
  ['0', 'High/critical CVEs shipped'],
]

const DISCIPLINES: Array<{ icon: React.ComponentType<{ className?: string }>; name: string; body: string }> = [
  {
    icon: FlaskConical,
    name: 'Characterization',
    body: '27 methods across electrical, optical, structural, and chemical metrology — each backed by the named physics that interprets it.',
  },
  {
    icon: Cpu,
    name: 'Process control & MES',
    body: 'Seven process modules with an engineering console and a production MES view, exercised by hardware-in-the-loop simulators until your tools connect.',
  },
  {
    icon: ClipboardCheck,
    name: 'LIMS & ELN',
    body: 'Samples, custody, recipes with PI approval, SOPs, and Part 11 e-signatures — the paperwork layer, made load-bearing.',
  },
  {
    icon: LineChart,
    name: 'SPC & ML',
    body: 'Western Electric rules and capability indices evaluated on write; virtual metrology and AutoML only where models earn their keep.',
  },
]

const CATALOGUE: Array<{ icon: React.ComponentType<{ className?: string }>; name: string; body: string }> = [
  { icon: Zap, name: 'Electrical', body: 'Four-point probe, Hall, I-V/C-V, device analysis, DLTS, EBIC, PCD — resistivity to deep-level traps.' },
  { icon: Waves, name: 'Optical', body: 'Ellipsometry, UV-Vis-NIR with Tauc analysis, FTIR, Raman, photoluminescence.' },
  { icon: Microscope, name: 'Structural', body: 'XRD with Bragg/Scherrer analysis, SEM, TEM, AFM, ISO-4287 roughness.' },
  { icon: Atom, name: 'Chemical', body: 'XPS, XRF surface analysis; SIMS, RBS, NAA depth and bulk composition.' },
  { icon: Layers, name: 'Process modules', body: 'CVD, PVD, CMP, diffusion, oxidation, ion implant, RTP — console and MES views.' },
  { icon: Activity, name: 'SPC & ML', body: 'Control charts, capability, drift detection; virtual metrology and AutoML.' },
]

const SELECTED: Array<{ icon: React.ComponentType<{ className?: string }>; code: string; name: string; body: string; tags: string[] }> = [
  { icon: Zap, code: 'EL-4PP', name: 'Four-point probe', body: 'Sheet resistance and resistivity mapping with correction factors.', tags: ['ELECTRICAL'] },
  { icon: Waves, code: 'OP-SE', name: 'Ellipsometry', body: 'Film thickness and optical constants from Ψ/Δ model fitting.', tags: ['OPTICAL'] },
  { icon: Microscope, code: 'ST-XRD', name: 'X-ray diffraction', body: 'Phase, strain, and crystallite size via Bragg and Scherrer.', tags: ['STRUCTURAL'] },
  { icon: Layers, code: 'PC-RTP', name: 'RTP module', body: 'Multi-zone thermal recipes with ramp profiling and SPC.', tags: ['PROCESS', 'MES'] },
]

const COMMITMENTS: Array<[string, string, string]> = [
  ['01', 'One schema, four disciplines', 'Metrology, process, quality, and records usually live in four systems that meet in a spreadsheet. Here they share one schema, one audit trail, one login.'],
  ['02', 'Real physics or an honest error', 'Deal–Grove, Tauc, Scherrer, LSS range theory — named, versioned, tested. A failed analysis returns the failure with its reason, never a plausible-looking number.'],
  ['03', 'The audit is architecture', 'Row-level security is enforced by the database on all 91 org-scoped tables; every authenticated mutation writes an audit row. Compliance is not left to memory.'],
  ['04', 'Proof over promises', 'Playwright drives the real UI against live services in CI; releases are Trivy-gated to zero high/critical CVEs with published SBOMs. Red suite, no merge.'],
]

const APPLICATIONS: Array<{ icon: React.ComponentType<{ className?: string }>; name: string; body: string }> = [
  { icon: Beaker, name: 'University nanofabs', body: 'Shared instruments, rotating users, and publication-grade provenance on every measurement.' },
  { icon: FlaskConical, name: 'Compound-semi R&D', body: 'GaN, SiC, and III-V programs tracking epi, implant, and anneal splits across methods.' },
  { icon: Microscope, name: 'Failure analysis labs', body: 'Chain of custody from intake to signed report, with every technique on one record.' },
  { icon: Cpu, name: 'Pilot-line MES', body: 'Small-lot production needing run tracking, SPC gates, and equipment state without fab-scale MES cost.' },
  { icon: ClipboardCheck, name: 'Metrology services', body: 'Client-facing labs that live on turnaround time and defensible, signed results.' },
  { icon: ShieldCheck, name: 'Regulated QA', body: 'Part 11 signatures, append-only audit, and access control that survives an auditor.' },
]

export default function LandingPage() {
  return (
    <PageShell>
      {/* ---------------------------------------------------------- hero */}
      <section className="mx-auto grid max-w-6xl grid-cols-1 gap-14 px-6 pb-16 pt-16 lg:grid-cols-[1.15fr_0.85fr] lg:pt-20">
        <div>
          <p className="text-[11px] font-medium uppercase tracking-[0.2em] text-zinc-500">
            Semiconductor lab platform
          </p>
          <h1 className="mt-4 text-4xl font-semibold leading-[1.1] tracking-tight text-zinc-900 sm:text-[2.85rem]">
            Metrology, process, and records — engineered as one system.
          </h1>
          <p className="mt-5 max-w-xl text-[15.5px] leading-relaxed text-zinc-600">
            Instruments, physics, SPC, and the LIMS meet in different software
            in most labs, and the gaps between them are where data dies.
            SPECTRA-Lab runs all four on one schema — deployed in your cloud
            or on-prem, behind your SSO.
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Link
              href="/platform"
              className="rounded-[4px] bg-[#4338ca] px-5 py-2.5 text-[13.5px] font-medium text-white transition-colors hover:bg-[#3730a3]"
            >
              Browse the catalogue
            </Link>
            <Link
              href="/contact"
              className="rounded-[4px] border border-zinc-300 bg-white px-5 py-2.5 text-[13.5px] font-medium text-zinc-800 transition-colors hover:border-zinc-400"
            >
              Request a pilot
            </Link>
          </div>
        </div>

        {/* Module panel — the ATLAS-style family index. */}
        <div>
          <p className="text-[11px] font-medium uppercase tracking-[0.2em] text-zinc-500">
            Platform modules
          </p>
          <ul className="mt-4">
            {FAMILIES.map((f) => (
              <li key={f.name}>
                <Link
                  href="/platform"
                  className="group flex items-center gap-3.5 border-t border-[#e7e4dc] py-3.5 last:border-b"
                >
                  <f.icon className="h-5 w-5 text-[#4338ca]" />
                  <span className="flex-1 text-[14px] text-zinc-800 group-hover:text-zinc-950">
                    {f.name}
                  </span>
                  <span className="font-mono text-[12px] text-zinc-400">{f.count}</span>
                </Link>
              </li>
            ))}
          </ul>
        </div>
      </section>

      {/* ---------------------------------------------------- stats band */}
      <section className="border-y border-[#e7e4dc] bg-[#efede6]">
        <div className="mx-auto grid max-w-6xl grid-cols-2 divide-x divide-[#dedbd2] px-6 md:grid-cols-4">
          {STATS.map(([num, label]) => (
            <div key={label} className="px-6 py-7 first:pl-0">
              <p className="font-mono text-[26px] font-medium tabular-nums text-zinc-900">{num}</p>
              <p className="mt-1 text-[10.5px] font-medium uppercase tracking-[0.16em] text-zinc-500">
                {label}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* ---------------------------------------------------- disciplines */}
      <section className="mx-auto max-w-6xl px-6 py-20">
        <SectionHead
          kicker="One platform"
          title="Four disciplines, one engineering stack"
          lede="Metrology wants physics. Process wants real time. Quality wants statistics. Records want signatures that survive an audit. Point tools each pick one; the lab pays for the seams."
        />
        <div className="mt-10 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {DISCIPLINES.map((d) => (
            <div key={d.name} className="rounded-md border border-[#e7e4dc] bg-white p-6">
              <d.icon className="h-5 w-5 text-[#4338ca]" />
              <p className="mt-4 text-[15px] font-semibold text-zinc-900">{d.name}</p>
              <p className="mt-2 text-[13px] leading-relaxed text-zinc-600">{d.body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ------------------------------------------------------ catalogue */}
      <section className="border-y border-[#e7e4dc] bg-[#f1efe9]">
        <div className="mx-auto max-w-6xl px-6 py-20">
          <SectionHead
            kicker="Catalogue"
            title="What we run"
            lede="Six families that compose into a working lab — or drop into the workflows you already have."
          />
          <div className="mt-10 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {CATALOGUE.map((c) => (
              <div key={c.name} className="group rounded-md border border-[#e7e4dc] bg-white p-6">
                <c.icon className="h-5 w-5 text-[#4338ca]" />
                <p className="mt-4 text-[15px] font-semibold text-zinc-900">{c.name}</p>
                <p className="mt-2 text-[13px] leading-relaxed text-zinc-600">{c.body}</p>
                <Link
                  href="/platform"
                  className="mt-4 inline-flex items-center gap-1 text-[13px] font-medium text-zinc-800 group-hover:text-[#4338ca]"
                >
                  View methods <span aria-hidden>→</span>
                </Link>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ------------------------------------------------ selected methods */}
      <section className="mx-auto max-w-6xl px-6 py-20">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <SectionHead kicker="Selected methods" title="Start here" />
          <Link
            href="/platform"
            className="text-[13px] font-medium text-zinc-800 hover:text-[#4338ca]"
          >
            All 27 methods <span aria-hidden>→</span>
          </Link>
        </div>
        <div className="mt-8 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {SELECTED.map((m) => (
            <div key={m.code} className="flex flex-col rounded-md border border-[#e7e4dc] bg-white p-5">
              <div className="flex items-center justify-between">
                <m.icon className="h-5 w-5 text-zinc-500" />
                <span className="rounded-[3px] border border-[#d8d4c9] px-1.5 py-0.5 font-mono text-[9px] tracking-[0.12em] text-zinc-500">
                  AVAILABLE
                </span>
              </div>
              <p className="mt-4 font-mono text-[10.5px] tracking-[0.08em] text-zinc-400">{m.code}</p>
              <p className="mt-1 text-[14.5px] font-semibold text-zinc-900">{m.name}</p>
              <p className="mt-1.5 flex-1 text-[12.5px] leading-relaxed text-zinc-600">{m.body}</p>
              <div className="mt-4 flex items-center justify-between border-t border-[#eeece5] pt-3">
                <div className="flex gap-1.5">
                  {m.tags.map((t) => (
                    <span key={t} className="rounded-[3px] bg-[#f1efe9] px-1.5 py-0.5 font-mono text-[9px] tracking-[0.1em] text-zinc-500">
                      {t}
                    </span>
                  ))}
                </div>
                <Link href="/platform" aria-label={`View ${m.name}`} className="text-zinc-400 hover:text-[#4338ca]">
                  →
                </Link>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* ------------------------------------------------------ SPC feature */}
      <section className="border-y border-[#e7e4dc] bg-[#f1efe9]">
        <div className="mx-auto grid max-w-6xl grid-cols-1 items-center gap-12 px-6 py-20 lg:grid-cols-2">
          <div>
            <SectionHead
              kicker="Statistical process control"
              title="Drift gets caught before the lot does"
              lede="Every measurement series feeds the SPC engine on write — Western Electric rules, Cp/Cpk, EWMA, CUSUM — not in a weekly review meeting. Violations land in the notification feed with the evidence attached."
            />
            <Link
              href="/platform"
              className="mt-7 inline-block rounded-[4px] border border-zinc-300 bg-white px-5 py-2.5 text-[13.5px] font-medium text-zinc-800 transition-colors hover:border-zinc-400"
            >
              About the SPC engine
            </Link>
          </div>
          {/* The actual product's instrument styling, framed as a screenshot. */}
          <div className="space-y-3">
            <div className="overflow-hidden rounded-lg border border-[#dedbd2] shadow-sm">
              <SPCChart className="block w-full" />
            </div>
            <AuditStrip className="shadow-sm" />
          </div>
        </div>
      </section>

      {/* ----------------------------------------------------- commitments */}
      <section className="mx-auto grid max-w-6xl grid-cols-1 gap-12 px-6 py-20 lg:grid-cols-[0.8fr_1.2fr]">
        <div>
          <p className="text-[11px] font-medium uppercase tracking-[0.2em] text-zinc-500">How we build</p>
          <h2 className="mt-3 text-[1.75rem] font-semibold leading-tight tracking-tight text-zinc-900 sm:text-3xl">
            Four commitments we design against
          </h2>
        </div>
        <div className="grid grid-cols-1 gap-x-10 gap-y-9 sm:grid-cols-2">
          {COMMITMENTS.map(([num, title, body]) => (
            <div key={num}>
              <p className="font-mono text-[11px] text-[#4338ca]">{num}</p>
              <p className="mt-1.5 text-[14.5px] font-semibold text-zinc-900">{title}</p>
              <p className="mt-2 text-[13px] leading-relaxed text-zinc-600">{body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ---------------------------------------------------- applications */}
      <section className="border-t border-[#e7e4dc]">
        <div className="mx-auto max-w-6xl px-6 py-20">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <SectionHead kicker="In the lab" title="Where the platform goes to work" />
            <Link href="/contact" className="text-[13px] font-medium text-zinc-800 hover:text-[#4338ca]">
              Discuss your lab <span aria-hidden>→</span>
            </Link>
          </div>
          <div className="mt-10 grid grid-cols-1 gap-px overflow-hidden rounded-md border border-[#e7e4dc] bg-[#e7e4dc] sm:grid-cols-2 lg:grid-cols-3">
            {APPLICATIONS.map((a) => (
              <div key={a.name} className="bg-white p-6">
                <a.icon className="h-5 w-5 text-[#4338ca]" />
                <p className="mt-4 text-[14.5px] font-semibold text-zinc-900">{a.name}</p>
                <p className="mt-2 text-[13px] leading-relaxed text-zinc-600">{a.body}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------------- cta */}
      <section className="border-t border-[#e7e4dc] bg-[#f1efe9]">
        <div className="mx-auto max-w-6xl px-6 py-16">
          <h2 className="text-[1.6rem] font-semibold tracking-tight text-zinc-900 sm:text-3xl">
            Tell us what you measure.
          </h2>
          <p className="mt-3 max-w-xl text-[14.5px] leading-relaxed text-zinc-600">
            Send us the lab profile — instruments, methods, compliance regime,
            where it has to run — and we will come back with a pilot scope and
            a fixed price.
          </p>
          <div className="mt-7 flex flex-wrap gap-3">
            <Link
              href="/contact"
              className="rounded-[4px] bg-[#4338ca] px-5 py-2.5 text-[13.5px] font-medium text-white transition-colors hover:bg-[#3730a3]"
            >
              Request a pilot
            </Link>
            <Link
              href="/platform"
              className="rounded-[4px] border border-zinc-300 bg-white px-5 py-2.5 text-[13.5px] font-medium text-zinc-800 transition-colors hover:border-zinc-400"
            >
              Browse the catalogue
            </Link>
          </div>
        </div>
      </section>
    </PageShell>
  )
}
