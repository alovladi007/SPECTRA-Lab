'use client'

/** Platform page — the full catalogue. Same copy policy as the landing
 *  page: everything here is verifiable in the repository. */

import Link from 'next/link'
import { PageShell, SectionHead } from '@/components/marketing/Shell'
import { SPCChart, WaferMap } from '@/components/marketing/visuals'

const METHODS: Array<[string, string, Array<[string, string]>]> = [
  ['Electrical', 'EL', [
    ['4PP', 'Four-point probe'], ['HALL', 'Hall effect'], ['IV', 'I-V sweep'],
    ['CV', 'C-V profiling'], ['BJT', 'BJT analysis'], ['MOS', 'MOSFET analysis'],
    ['PV', 'Solar cell testing'], ['DLTS', 'DLTS'], ['EBIC', 'EBIC'], ['PCD', 'PCD lifetime'],
  ]],
  ['Optical', 'OP', [
    ['UVN', 'UV-Vis-NIR (Tauc)'], ['FTIR', 'FTIR'], ['RAM', 'Raman'],
    ['SE', 'Spectroscopic ellipsometry'], ['PL', 'Photoluminescence'],
  ]],
  ['Structural', 'ST', [
    ['XRD', 'XRD (Bragg / Scherrer)'], ['SEM', 'SEM'], ['TEM', 'TEM'],
    ['AFM', 'AFM'], ['OM', 'Optical microscopy'], ['RGH', 'ISO-4287 roughness'],
  ]],
  ['Chemical', 'CH', [
    ['XPS', 'XPS'], ['XRF', 'XRF'], ['SIMS', 'SIMS'],
    ['RBS', 'RBS'], ['NAA', 'NAA'], ['ETCH', 'Etch analysis'],
  ]],
]

const PROCESS = [
  ['CVD', 'LPCVD, PECVD, MOCVD, AACVD — recipes, tool status, run telemetry, per-zone SPC.'],
  ['PVD', 'Sputter, evaporation, PLD with target/chamber management and MES KPIs.'],
  ['CMP', 'Pad, slurry, and conditioner lifecycle with removal-rate tracking.'],
  ['Diffusion', 'B, P, As, Sb with real dopant-profile physics.'],
  ['Oxidation', 'Deal–Grove kinetics; wet/dry ambients; thickness prediction vs. measurement.'],
  ['Ion implantation', 'LSS range theory, dose integration, beam telemetry via HIL simulator.'],
  ['RTP', 'Multi-zone thermal recipes with ramp profiling and overshoot analysis.'],
]

const ARCH = [
  ['Three services, one schema', 'Analysis, LIMS, and process control — FastAPI services over a shared PostgreSQL schema with Alembic migrations. One login authorizes all three.'],
  ['Async where it matters', 'Celery workers execute long-running process jobs and scheduled sweeps; WebSocket telemetry streams live runs to the console.'],
  ['One front end', 'A single Next.js application: 87 pages, typed API clients, runtime-env proxy so the same image runs in dev, compose, and Kubernetes.'],
  ['Deploy anywhere', 'Tag-triggered CD builds four images, scans them to zero high/critical CVEs, and applies manifests covering every workload — services, workers, object storage, database, backups.'],
]

export default function PlatformPage() {
  return (
    <PageShell>
      <section className="mx-auto max-w-6xl px-6 pb-4 pt-16">
        <SectionHead
          kicker="Platform"
          title="From raw signal to signed record."
          lede="SPECTRA-Lab is the system of record for a working lab: the measurement, the physics that interpreted it, the SPC verdict on it, and the signature that approved it — one traceable chain."
        />
      </section>

      {/* methods catalogue */}
      <section className="mx-auto max-w-6xl px-6 py-14">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <p className="text-[11px] font-medium uppercase tracking-[0.2em] text-zinc-500">
            Characterization coverage
          </p>
          <p className="font-mono text-[12px] text-zinc-400">27 METHODS · 4 FAMILIES</p>
        </div>
        <div className="mt-5 grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {METHODS.map(([family, prefix, list]) => (
            <div key={family} className="rounded-md border border-[#e7e4dc] bg-white p-6">
              <div className="flex items-baseline justify-between">
                <p className="text-[15px] font-semibold text-zinc-900">{family}</p>
                <p className="font-mono text-[11px] text-zinc-400">{list.length}</p>
              </div>
              <ul className="mt-4 space-y-2">
                {list.map(([code, name]) => (
                  <li key={code} className="flex items-baseline gap-2.5 border-t border-[#f1efe9] pt-2 text-[13px] first:border-t-0 first:pt-0">
                    <span className="w-12 shrink-0 font-mono text-[10.5px] tracking-wide text-zinc-400">
                      {prefix}-{code}
                    </span>
                    <span className="text-zinc-700">{name}</span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
        <p className="mt-4 text-[12.5px] text-zinc-500">
          Each method ships with a real physics backend and unit tests — not a form that stores numbers.
        </p>
      </section>

      {/* process modules */}
      <section className="border-y border-[#e7e4dc] bg-[#f1efe9]">
        <div className="mx-auto grid max-w-6xl grid-cols-1 gap-12 px-6 py-16 lg:grid-cols-[1.15fr_0.85fr]">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-[0.2em] text-zinc-500">
              Process control &amp; MES
            </p>
            <div className="mt-5 grid grid-cols-1 gap-x-10 gap-y-5 md:grid-cols-2">
              {PROCESS.map(([name, desc]) => (
                <div key={name} className="border-l-2 border-[#4338ca]/30 pl-4">
                  <p className="text-[14px] font-semibold text-zinc-900">{name}</p>
                  <p className="mt-1 text-[13px] leading-relaxed text-zinc-600">{desc}</p>
                </div>
              ))}
            </div>
            <p className="mt-7 max-w-2xl text-[13px] leading-relaxed text-zinc-500">
              Until your tools are connected, hardware-in-the-loop simulators
              drive every module with deterministic, virtual-clock physics —
              operators train on, and integrators test against, the real
              workflows.
            </p>
          </div>
          <div className="space-y-3">
            <div className="overflow-hidden rounded-lg border border-[#dedbd2] shadow-sm">
              <SPCChart className="block w-full" />
            </div>
            <div className="mx-auto w-3/4 overflow-hidden rounded-lg border border-[#dedbd2] bg-[#101319] p-4 shadow-sm">
              <WaferMap className="w-full" />
            </div>
          </div>
        </div>
      </section>

      {/* architecture */}
      <section className="mx-auto max-w-6xl px-6 py-16">
        <p className="text-[11px] font-medium uppercase tracking-[0.2em] text-zinc-500">Architecture</p>
        <div className="mt-5 grid grid-cols-1 gap-5 md:grid-cols-2">
          {ARCH.map(([t, d]) => (
            <div key={t} className="rounded-md border border-[#e7e4dc] bg-white p-6">
              <p className="text-[14.5px] font-semibold text-zinc-900">{t}</p>
              <p className="mt-2 text-[13px] leading-relaxed text-zinc-600">{d}</p>
            </div>
          ))}
        </div>
        <div className="mt-10 flex flex-wrap items-center gap-3">
          <Link
            href="/security"
            className="rounded-[4px] border border-zinc-300 bg-white px-5 py-2.5 text-[13.5px] font-medium text-zinc-800 transition-colors hover:border-zinc-400"
          >
            Read the security page
          </Link>
          <Link
            href="/contact"
            className="rounded-[4px] bg-[#4338ca] px-5 py-2.5 text-[13.5px] font-medium text-white transition-colors hover:bg-[#3730a3]"
          >
            Request a pilot
          </Link>
        </div>
      </section>
    </PageShell>
  )
}
