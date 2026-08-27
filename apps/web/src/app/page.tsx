'use client'

/**
 * Public landing page (marketing). Replaced the old gradient splash-and-
 * redirect: `/` is now the commercial front door; the app lives behind
 * /login → /dashboard. Copy policy: every number on this page is
 * verifiable in this repository — no invented customers, logos, or stats.
 */

import Link from 'next/link'
import { PageShell, SectionHead, SpectralRule } from '@/components/marketing/Shell'
import { AuditStrip, SPCChart, WaferMap } from '@/components/marketing/visuals'

const PILLARS = [
  {
    name: 'Characterization',
    desc: 'Electrical, optical, structural, and chemical metrology — 30+ methods from four-point probe to XRD, each backed by real physics, not lookup tables.',
    items: ['4PP · Hall · C-V · DLTS', 'Ellipsometry · FTIR · Raman · PL', 'XRD · microscopy · roughness', 'XPS · XRF · SIMS · RBS'],
  },
  {
    name: 'Process control & MES',
    desc: 'Seven process modules with both an engineering console and a production MES view, driven by hardware-in-the-loop simulators until your tools connect.',
    items: ['CVD · PVD · CMP', 'Diffusion · Oxidation', 'Ion implant · RTP', 'WebSocket telemetry'],
  },
  {
    name: 'LIMS & ELN',
    desc: 'Samples, recipes with PI approval, SOPs, chain of custody, and an ELN with 21 CFR Part 11 electronic signatures. Reports generated on demand.',
    items: ['Sample lifecycle + custody', 'Recipe approval workflow', 'Part 11 e-signatures', 'FAIR data export'],
  },
  {
    name: 'SPC & ML',
    desc: 'Western Electric rules, capability indices, and drift detection on every series; virtual metrology and AutoML where models earn their keep.',
    items: ['X̄-R · I-MR · EWMA · CUSUM', 'Cp/Cpk/Pp/Ppk', 'Drift + anomaly detection', 'Model registry + A/B'],
  },
]

const PROOF = [
  ['200', 'API endpoints, audited live'],
  ['~965', 'backend tests in CI'],
  ['91', 'tables under row-level security'],
  ['0', 'HIGH/CRITICAL CVEs shipped'],
]

export default function LandingPage() {
  return (
    <PageShell>
      {/* ---------------------------------------------------------- hero */}
      <section className="relative overflow-hidden">
        <div className="mx-auto grid max-w-6xl grid-cols-1 items-center gap-14 px-6 pb-20 pt-20 lg:grid-cols-[1.1fr_0.9fr] lg:pt-28">
          <div>
            <p className="text-[13px] font-medium uppercase tracking-[0.18em] text-zinc-500">
              Semiconductor lab operations
            </p>
            <h1 className="mt-4 text-4xl font-semibold leading-[1.08] tracking-tight text-white sm:text-5xl lg:text-[3.4rem]">
              The instrument-to-insight platform for semiconductor labs.
            </h1>
            <p className="mt-6 max-w-xl text-lg leading-relaxed text-zinc-400">
              Characterization, process control, SPC, and LIMS in one system —
              so a measurement becomes a governed, signed, tenant-isolated
              record the moment it exists. Deployed in your cloud or on-prem.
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
                Explore the platform
              </Link>
            </div>
            <p className="mt-6 text-[13px] text-zinc-600">
              Every number on this page is verifiable in the codebase.
            </p>
          </div>
          <div className="relative mx-auto w-full max-w-md lg:max-w-none">
            <WaferMap className="w-full drop-shadow-[0_0_60px_rgba(125,211,252,0.07)]" />
          </div>
        </div>
      </section>

      {/* ------------------------------------------------------ proof bar */}
      <section className="border-y border-white/10 bg-[#0e1117]">
        <div className="mx-auto grid max-w-6xl grid-cols-2 divide-x divide-white/10 px-6 md:grid-cols-4">
          {PROOF.map(([num, label]) => (
            <div key={label} className="px-6 py-8 first:pl-0 last:pr-0">
              <p className="font-mono text-3xl font-semibold text-white">{num}</p>
              <p className="mt-1 text-[13px] leading-snug text-zinc-500">{label}</p>
            </div>
          ))}
        </div>
      </section>

      {/* -------------------------------------------------------- pillars */}
      <section className="mx-auto max-w-6xl px-6 py-24">
        <SectionHead
          kicker="One platform"
          title="Four disciplines that usually live in four systems."
          lede="Point tools leave your lab stitching CSVs between a LIMS, an SPC package, and whatever the process engineers built in spreadsheets. SPECTRA-Lab runs them on one schema, one audit trail, one login."
        />
        <div className="mt-14 grid grid-cols-1 gap-px overflow-hidden rounded-xl border border-white/10 bg-white/10 sm:grid-cols-2">
          {PILLARS.map((p) => (
            <div key={p.name} className="bg-[#0e1117] p-8">
              <h3 className="text-lg font-semibold text-white">{p.name}</h3>
              <p className="mt-3 text-sm leading-relaxed text-zinc-400">{p.desc}</p>
              <ul className="mt-5 grid grid-cols-2 gap-x-4 gap-y-1.5">
                {p.items.map((it) => (
                  <li key={it} className="font-mono text-[12px] text-zinc-500">
                    {it}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </section>

      {/* ----------------------------------------------------- spc strip */}
      <section className="border-y border-white/10 bg-[#0e1117]">
        <div className="mx-auto grid max-w-6xl grid-cols-1 items-center gap-12 px-6 py-20 lg:grid-cols-2">
          <div>
            <SectionHead
              kicker="Statistical process control"
              title="Drift gets caught before the lot does."
              lede="Every measurement series feeds the SPC engine: Western Electric rules, capability indices, EWMA and CUSUM — evaluated on write, not in a weekly review meeting. Violations land in the notification feed with the evidence attached."
            />
            <div className="mt-8">
              <AuditStrip />
            </div>
          </div>
          <SPCChart className="w-full" />
        </div>
      </section>

      {/* ------------------------------------------------------- honesty */}
      <section className="mx-auto max-w-6xl px-6 py-24">
        <div className="grid grid-cols-1 gap-12 lg:grid-cols-[0.9fr_1.1fr]">
          <SectionHead
            kicker="Engineering culture"
            title="Honest software for people who measure things."
            lede="A metrology platform that fabricates numbers is worse than none. SPECTRA-Lab's rule is absolute: real physics or an honest error — never a placeholder dressed as data."
          />
          <div className="grid grid-cols-1 gap-6 sm:grid-cols-2">
            {[
              ['Zero fabricated values', 'Every dashboard number traces to a real computation or a real row. Unfinished features say so.'],
              ['Errors that tell the truth', 'A failed analysis returns the failure — 4xx/5xx with the reason — not a plausible-looking result.'],
              ['Physics you can check', 'Deal–Grove, Tauc, Scherrer, LSS range theory: the models are named, versioned, and tested.'],
              ['Proof over promises', 'Playwright drives the real UI against live services in CI. If the smoke suite fails, nothing merges.'],
            ].map(([t, d]) => (
              <div key={t} className="rounded-xl border border-white/10 bg-[#0e1117] p-6">
                <p className="font-medium text-white">{t}</p>
                <p className="mt-2 text-sm leading-relaxed text-zinc-400">{d}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ----------------------------------------------------------- cta */}
      <section className="border-t border-white/10 bg-[#0e1117]">
        <div className="mx-auto max-w-6xl px-6 py-20">
          <div className="overflow-hidden rounded-2xl border border-white/10">
            <SpectralRule />
            <div className="flex flex-col items-start justify-between gap-8 bg-[#101319] p-10 md:flex-row md:items-center">
              <div>
                <h2 className="text-2xl font-semibold tracking-tight text-white sm:text-3xl">
                  Run it against your lab&apos;s reality.
                </h2>
                <p className="mt-3 max-w-lg text-zinc-400">
                  Pilots deploy to your infrastructure — your cluster, your
                  data, your instruments. We&apos;ll help you wire the first
                  method end to end.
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
        </div>
      </section>
    </PageShell>
  )
}
