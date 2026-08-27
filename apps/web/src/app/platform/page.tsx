'use client'

/** Platform page — the deep tour. Same copy policy as the landing page:
 *  everything here is verifiable in the repository. */

import Link from 'next/link'
import { PageShell, SectionHead } from '@/components/marketing/Shell'

const METHODS: Array<[string, string[]]> = [
  ['Electrical', ['Four-point probe', 'Hall effect', 'I-V / C-V profiling', 'BJT + MOSFET analysis', 'Solar cell testing', 'DLTS', 'EBIC', 'PCD lifetime']],
  ['Optical', ['UV-Vis-NIR (Tauc)', 'FTIR', 'Raman', 'Spectroscopic ellipsometry', 'Photoluminescence']],
  ['Structural', ['XRD (Bragg / Scherrer)', 'SEM · TEM · AFM', 'Optical microscopy', 'ISO-4287 roughness']],
  ['Chemical', ['XPS', 'XRF', 'SIMS', 'RBS', 'NAA', 'Etch analysis']],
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
  ['Three services, one schema', 'Analysis (8001), LIMS (8002), and process control (8003) — FastAPI services over a shared PostgreSQL schema with Alembic migrations. One login authorizes all three.'],
  ['Async where it matters', 'Celery workers execute long-running process jobs and scheduled sweeps; WebSocket telemetry streams live runs to the console.'],
  ['Next.js front end', 'A single App-Router application: 87 pages, typed API clients, runtime-env proxy so the same image runs in dev, compose, and Kubernetes.'],
  ['Deploy anywhere', 'Tag-triggered CD builds four images, scans them to zero HIGH/CRITICAL CVEs, and applies Kustomize manifests covering every workload — services, workers, MinIO, Postgres, redis, backups.'],
]

export default function PlatformPage() {
  return (
    <PageShell>
      <section className="mx-auto max-w-6xl px-6 pb-4 pt-20">
        <SectionHead
          kicker="Platform"
          title="From raw signal to signed record."
          lede="SPECTRA-Lab is the system of record for a working lab: the measurement, the physics that interpreted it, the SPC verdict on it, and the signature that approved it — all one traceable chain."
        />
      </section>

      {/* methods */}
      <section className="mx-auto max-w-6xl px-6 py-16">
        <h3 className="text-sm font-medium uppercase tracking-[0.18em] text-zinc-500">
          Characterization coverage
        </h3>
        <div className="mt-6 grid grid-cols-1 gap-px overflow-hidden rounded-xl border border-white/10 bg-white/10 sm:grid-cols-2 lg:grid-cols-4">
          {METHODS.map(([family, list]) => (
            <div key={family} className="bg-[#0e1117] p-6">
              <p className="font-semibold text-white">{family}</p>
              <ul className="mt-4 space-y-1.5">
                {list.map((m) => (
                  <li key={m} className="text-[13px] text-zinc-400">
                    {m}
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
        <p className="mt-4 text-[13px] text-zinc-600">
          Each method ships with a real physics backend and unit tests — not a form that stores numbers.
        </p>
      </section>

      {/* process modules */}
      <section className="border-y border-white/10 bg-[#0e1117]">
        <div className="mx-auto max-w-6xl px-6 py-16">
          <h3 className="text-sm font-medium uppercase tracking-[0.18em] text-zinc-500">
            Process control &amp; MES
          </h3>
          <div className="mt-6 grid grid-cols-1 gap-x-12 gap-y-6 md:grid-cols-2">
            {PROCESS.map(([name, desc]) => (
              <div key={name} className="flex gap-4 border-l border-white/10 pl-4">
                <div>
                  <p className="font-medium text-white">{name}</p>
                  <p className="mt-1 text-sm leading-relaxed text-zinc-400">{desc}</p>
                </div>
              </div>
            ))}
          </div>
          <p className="mt-8 max-w-2xl text-sm leading-relaxed text-zinc-500">
            Until your tools are connected, hardware-in-the-loop simulators
            drive every module with deterministic, virtual-clock physics — so
            operators train on, and integrators test against, the real
            workflows.
          </p>
        </div>
      </section>

      {/* architecture */}
      <section className="mx-auto max-w-6xl px-6 py-16">
        <h3 className="text-sm font-medium uppercase tracking-[0.18em] text-zinc-500">
          Architecture
        </h3>
        <div className="mt-6 grid grid-cols-1 gap-6 md:grid-cols-2">
          {ARCH.map(([t, d]) => (
            <div key={t} className="rounded-xl border border-white/10 bg-[#0e1117] p-6">
              <p className="font-medium text-white">{t}</p>
              <p className="mt-2 text-sm leading-relaxed text-zinc-400">{d}</p>
            </div>
          ))}
        </div>
        <div className="mt-12 flex flex-wrap items-center gap-4">
          <Link
            href="/security"
            className="rounded-md border border-white/15 px-5 py-2.5 text-sm text-zinc-200 transition-colors hover:border-white/30"
          >
            Read the security page
          </Link>
          <Link
            href="/contact"
            className="rounded-md bg-white px-5 py-2.5 text-sm font-medium text-zinc-900 transition-colors hover:bg-zinc-200"
          >
            Request a pilot
          </Link>
        </div>
      </section>
    </PageShell>
  )
}
