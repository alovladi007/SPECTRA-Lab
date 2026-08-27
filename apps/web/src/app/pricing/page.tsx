'use client'

/** Pricing page. Honest shape: pilots are how labs actually buy platforms
 *  like this, so pricing is engagement-based — no invented per-seat
 *  numbers, no fake "most popular" badge. */

import Link from 'next/link'
import { PageShell, SectionHead } from '@/components/marketing/Shell'

const TIERS = [
  {
    name: 'Pilot',
    who: 'One lab, first method',
    desc: 'A scoped deployment on your infrastructure: one characterization or process module wired end to end, your data, your instruments, a defined success metric.',
    includes: ['Deployment to your cluster or on-prem', 'One method integrated end to end', 'Weekly working sessions', 'Fixed scope, fixed price'],
    cta: 'Start a pilot',
  },
  {
    name: 'Lab',
    who: 'A working facility',
    desc: 'The full platform in production for one organization: all methods, process modules, LIMS/ELN, SPC, SSO, and the upgrade path.',
    includes: ['Everything in Pilot', 'All modules + LIMS/ELN + SPC', 'SSO / OIDC integration', 'Upgrade + migration support'],
    cta: 'Discuss Lab pricing',
  },
  {
    name: 'Enterprise',
    who: 'Multi-site / regulated',
    desc: 'Multi-tenant deployments across facilities, compliance collaboration for regulated environments, and instrument-integration engineering.',
    includes: ['Everything in Lab', 'Multi-org tenancy', 'Compliance collaboration (GxP)', 'Custom instrument drivers'],
    cta: 'Talk to us',
  },
]

export default function PricingPage() {
  return (
    <PageShell>
      <section className="mx-auto max-w-6xl px-6 pb-4 pt-20">
        <SectionHead
          kicker="Pricing"
          title="Priced like infrastructure, sold like a project."
          lede="Lab platforms fail when they're bought off a feature grid. We price by engagement: prove it on one method first, then expand on evidence. Every tier deploys to infrastructure you control."
        />
      </section>

      <section className="mx-auto max-w-6xl px-6 py-14">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          {TIERS.map((t) => (
            <div key={t.name} className="flex flex-col rounded-xl border border-white/10 bg-[#0e1117] p-8">
              <p className="text-sm font-medium uppercase tracking-[0.15em] text-zinc-500">{t.name}</p>
              <p className="mt-1 text-lg font-semibold text-white">{t.who}</p>
              <p className="mt-4 text-sm leading-relaxed text-zinc-400">{t.desc}</p>
              <ul className="mt-6 flex-1 space-y-2">
                {t.includes.map((i) => (
                  <li key={i} className="flex items-start gap-2 text-sm text-zinc-300">
                    <span aria-hidden className="mt-[7px] h-1 w-3 shrink-0 bg-zinc-600" />
                    {i}
                  </li>
                ))}
              </ul>
              <Link
                href="/contact"
                className="mt-8 rounded-md border border-white/15 px-4 py-2.5 text-center text-sm text-zinc-200 transition-colors hover:border-white/40 hover:text-white"
              >
                {t.cta}
              </Link>
            </div>
          ))}
        </div>

        <div className="mt-14 max-w-2xl">
          <h3 className="font-medium text-white">Why no price table?</h3>
          <p className="mt-2 text-sm leading-relaxed text-zinc-400">
            Because a real quote depends on things a table can&apos;t know:
            how many instruments, which compliance regime, whose cluster, and
            how much integration engineering your first method needs. A pilot
            conversation takes thirty minutes and produces a fixed-scope,
            fixed-price proposal — which we&apos;d rather stand behind than a
            number invented for a webpage.
          </p>
        </div>
      </section>
    </PageShell>
  )
}
