'use client'

/**
 * Public landing page (marketing v2).
 *
 * Voice and structure: industrial product catalog, not SaaS template —
 * methods are named, coded objects; commitments are numbered; every
 * number is verifiable in this repository. The visual identity stays
 * dark precision-industrial (deliberately distinct from the sibling
 * ATLAS catalog site, which owns the light editorial look).
 */

import Link from 'next/link'
import { PageShell, SectionHead, SpectralRule } from '@/components/marketing/Shell'
import { AuditStrip, SPCChart, WaferMap } from '@/components/marketing/visuals'

const PROOF = [
  ['200', 'API endpoints, audited live'],
  ['~965', 'backend tests gating CI'],
  ['91', 'tables under row-level security'],
  ['0', 'high or critical CVEs shipped'],
]

const DISCIPLINES = [
  {
    name: 'Characterization',
    line: '30+ methods across electrical, optical, structural, and chemical metrology — each backed by the named physics that interprets it.',
  },
  {
    name: 'Process control & MES',
    line: 'Seven process modules with an engineering console and a production MES view, exercised by hardware-in-the-loop simulators until your tools connect.',
  },
  {
    name: 'LIMS & ELN',
    line: 'Samples, custody, recipes with PI approval, SOPs, and Part 11 e-signatures — the paperwork layer, made load-bearing.',
  },
  {
    name: 'SPC & ML',
    line: 'Western Electric rules and capability indices evaluated on write; virtual metrology and AutoML only where models earn their keep.',
  },
]

// Selected methods from the catalog — real codes, real physics.
const METHODS: Array<{ code: string; name: string; what: string; family: string }> = [
  { code: 'EL-4PP', name: 'Four-point probe', what: 'Sheet resistance and resistivity mapping', family: 'ELECTRICAL' },
  { code: 'EL-HALL', name: 'Hall effect', what: 'Carrier concentration and mobility', family: 'ELECTRICAL' },
  { code: 'EL-CV', name: 'C-V profiling', what: 'Doping profiles from MOS capacitors', family: 'ELECTRICAL' },
  { code: 'EL-DLTS', name: 'DLTS', what: 'Deep-level trap spectroscopy', family: 'ELECTRICAL' },
  { code: 'OP-SE', name: 'Ellipsometry', what: 'Film thickness and optical constants', family: 'OPTICAL' },
  { code: 'OP-PL', name: 'Photoluminescence', what: 'Bandgap and defect signatures', family: 'OPTICAL' },
  { code: 'ST-XRD', name: 'X-ray diffraction', what: 'Phase, strain, crystallite size', family: 'STRUCTURAL' },
  { code: 'CH-SIMS', name: 'SIMS', what: 'Elemental depth profiling', family: 'CHEMICAL' },
]

const COMMITMENTS: Array<[string, string, string]> = [
  [
    '01',
    'One schema, four disciplines',
    'Metrology, process, quality, and records usually live in four systems that meet in a spreadsheet. Here they share one schema, one audit trail, one login — a measurement is a governed record the moment it exists.',
  ],
  [
    '02',
    'Real physics or an honest error',
    'Deal–Grove, Tauc, Scherrer, LSS range theory — the models are named, versioned, and tested. A failed analysis returns the failure with its reason, never a plausible-looking number.',
  ],
  [
    '03',
    'The audit is architecture',
    'Row-level security is enforced by the database on all 91 org-scoped tables; every authenticated mutation writes an audit row via event listeners. Compliance is not left to endpoint authors to remember.',
  ],
  [
    '04',
    'Proof over promises',
    'Playwright drives the real UI against live services in CI; releases are Trivy-gated to zero HIGH/CRITICAL CVEs with published SBOMs. If the smoke suite fails, nothing merges.',
  ],
]

export default function LandingPage() {
  return (
    <PageShell>
      {/* ---------------------------------------------------------- hero */}
      <section className="relative overflow-hidden">
        <div className="mx-auto grid max-w-6xl grid-cols-1 items-center gap-16 px-6 pb-24 pt-20 lg:grid-cols-[1fr_0.92fr] lg:pt-28">
          <div>
            <p className="text-[13px] font-medium uppercase tracking-[0.2em] text-zinc-500">
              Semiconductor lab platform
            </p>
            <h1 className="mt-5 text-[2.6rem] font-semibold leading-[1.05] tracking-tight text-white sm:text-5xl lg:text-[3.5rem]">
              Metrology, process, and records — engineered as one system.
            </h1>
            <p className="mt-6 max-w-xl text-lg leading-relaxed text-zinc-400">
              Instruments, physics, SPC, and the LIMS meet in different
              software in most labs, and the gaps between them are where data
              dies. SPECTRA-Lab runs all four on one schema — deployed in
              your cloud or on-prem, behind your SSO.
            </p>
            <div className="mt-9 flex flex-wrap items-center gap-4">
              <Link
                href="/contact"
                className="rounded-md bg-white px-5 py-2.5 text-sm font-medium text-zinc-900 transition-colors hover:bg-zinc-200"
              >
                Request a pilot
              </Link>
              <Link
                href="/platform"
                className="rounded-md border border-white/15 px-5 py-2.5 text-sm text-zinc-200 transition-colors hover:border-white/30"
              >
                Browse the method catalog
              </Link>
            </div>
          </div>

          {/* Console stack: the product, not a decoration. */}
          <div className="relative mx-auto w-full max-w-md lg:max-w-none">
            <div className="relative">
              <div className="absolute -left-14 -top-10 hidden w-72 -rotate-2 lg:block">
                <WaferMap className="w-full opacity-95" />
              </div>
              <div className="relative ml-auto w-[86%] rounded-xl border border-white/10 bg-[#0e1117] p-3 shadow-2xl shadow-black/50">
                <div className="flex items-center justify-between px-2 pb-2 pt-1">
                  <p className="font-mono text-[11px] uppercase tracking-wider text-zinc-500">
                    run · ellipsometry · W-2231-D4
                  </p>
                  <span className="rounded-sm border border-emerald-500/30 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[10px] text-emerald-400">
                    IN CONTROL
                  </span>
                </div>
                <SPCChart className="w-full" />
              </div>
              <div className="relative -mt-3 ml-2 w-[80%] lg:ml-10">
                <AuditStrip />
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------ proof bar */}
      <section className="border-y border-white/10 bg-[#0e1117]">
        <div className="mx-auto grid max-w-6xl grid-cols-2 divide-x divide-white/10 px-6 md:grid-cols-4">
          {PROOF.map(([num, label]) => (
            <div key={label} className="px-6 py-8 first:pl-0 last:pr-0">
              <p className="font-mono text-3xl font-semibold tabular-nums text-white">{num}</p>
              <p className="mt-1.5 text-[12px] uppercase tracking-wider text-zinc-500">{label}</p>
            </div>
          ))}
        </div>
      </section>

      {/* ---------------------------------------------------- disciplines */}
      <section className="mx-auto max-w-6xl px-6 py-24">
        <SectionHead
          kicker="One platform"
          title="Four disciplines that punish software differently."
          lede="Metrology wants physics. Process wants real time. Quality wants statistics. Records want signatures that survive an audit. Point tools each pick one; the lab pays for the seams."
        />
        <div className="mt-12 grid grid-cols-1 gap-x-12 gap-y-8 md:grid-cols-2">
          {DISCIPLINES.map((d) => (
            <div key={d.name} className="border-l-2 border-white/10 pl-5">
              <h3 className="font-semibold text-white">{d.name}</h3>
              <p className="mt-2 text-sm leading-relaxed text-zinc-400">{d.line}</p>
            </div>
          ))}
        </div>
      </section>

      {/* -------------------------------------------------- method catalog */}
      <section className="border-y border-white/10 bg-[#0e1117]">
        <div className="mx-auto max-w-6xl px-6 py-24">
          <div className="flex flex-wrap items-end justify-between gap-6">
            <SectionHead
              kicker="Method catalog"
              title="Selected methods"
              lede="Every method is a first-class object: a physics backend, a typed API, unit tests, and an SPC feed — not a form that stores numbers."
            />
            <Link
              href="/platform"
              className="shrink-0 rounded-md border border-white/15 px-4 py-2 text-sm text-zinc-300 transition-colors hover:border-white/30 hover:text-white"
            >
              All 30+ methods
            </Link>
          </div>
          <div className="mt-12 grid grid-cols-1 gap-px overflow-hidden rounded-xl border border-white/10 bg-white/10 sm:grid-cols-2 lg:grid-cols-4">
            {METHODS.map((m) => (
              <div key={m.code} className="group bg-[#101319] p-5 transition-colors hover:bg-[#131722]">
                <div className="flex items-center justify-between">
                  <p className="font-mono text-[11px] tracking-wider text-zinc-500">{m.code}</p>
                  <span className="rounded-sm border border-white/10 px-1.5 py-0.5 font-mono text-[9px] tracking-wider text-zinc-500">
                    {m.family}
                  </span>
                </div>
                <p className="mt-3 font-medium text-white">{m.name}</p>
                <p className="mt-1.5 text-[13px] leading-relaxed text-zinc-400">{m.what}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* -------------------------------------------------------- process */}
      <section className="mx-auto max-w-6xl px-6 py-24">
        <div className="grid grid-cols-1 items-start gap-12 lg:grid-cols-[0.9fr_1.1fr]">
          <SectionHead
            kicker="Process control"
            title="Drift gets caught before the lot does."
            lede="Every measurement series feeds the SPC engine on write — Western Electric rules, Cp/Cpk, EWMA, CUSUM — not in a weekly review meeting. Violations land in the notification feed with the evidence attached."
          />
          <div className="space-y-4">
            <SPCChart className="w-full" />
            <p className="font-mono text-[12px] text-zinc-600">
              cvd · pvd · cmp · diffusion · oxidation · ion implant · rtp — each
              with an engineering console and a production MES view
            </p>
          </div>
        </div>
      </section>

      {/* ---------------------------------------------------- commitments */}
      <section className="border-y border-white/10 bg-[#0e1117]">
        <div className="mx-auto max-w-6xl px-6 py-24">
          <SectionHead
            kicker="How we build"
            title="Four commitments we design against."
          />
          <div className="mt-12 grid grid-cols-1 gap-x-14 gap-y-12 md:grid-cols-2">
            {COMMITMENTS.map(([num, title, body]) => (
              <div key={num} className="flex gap-6">
                <p className="font-mono text-sm text-zinc-600">{num}</p>
                <div>
                  <h3 className="font-semibold text-white">{title}</h3>
                  <p className="mt-2 text-sm leading-relaxed text-zinc-400">{body}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ----------------------------------------------------------- cta */}
      <section className="mx-auto max-w-6xl px-6 py-20">
        <div className="overflow-hidden rounded-2xl border border-white/10">
          <SpectralRule />
          <div className="flex flex-col items-start justify-between gap-8 bg-[#101319] p-10 md:flex-row md:items-center">
            <div>
              <h2 className="text-2xl font-semibold tracking-tight text-white sm:text-3xl">
                Run it against your lab&apos;s reality.
              </h2>
              <p className="mt-3 max-w-lg text-zinc-400">
                A pilot deploys to your infrastructure and wires one method
                end to end — raw signal to signed record — against a success
                metric we agree on first.
              </p>
            </div>
            <Link
              href="/contact"
              className="shrink-0 rounded-md bg-white px-6 py-3 text-sm font-medium text-zinc-900 transition-colors hover:bg-zinc-200"
            >
              Request a pilot
            </Link>
          </div>
        </div>
      </section>
    </PageShell>
  )
}
