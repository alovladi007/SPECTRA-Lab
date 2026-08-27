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
      <section className="mx-auto max-w-6xl px-6 pb-4 pt-16">
        <SectionHead
          kicker="Pricing"
          title="Priced like infrastructure, sold like a project."
          lede="Lab platforms fail when they're bought off a feature grid. We price by engagement: prove it on one method first, then expand on evidence. Every tier deploys to infrastructure you control."
        />
      </section>

      <section className="mx-auto max-w-6xl px-6 py-14">
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          {TIERS.map((t) => (
            <div key={t.name} className="flex flex-col rounded-md border border-[#e7e4dc] bg-white p-7">
              <p className="text-[11px] font-medium uppercase tracking-[0.18em] text-[#4338ca]">{t.name}</p>
              <p className="mt-1 text-[16px] font-semibold text-zinc-900">{t.who}</p>
              <p className="mt-3 text-[13px] leading-relaxed text-zinc-600">{t.desc}</p>
              <ul className="mt-6 flex-1 space-y-2">
                {t.includes.map((i) => (
                  <li key={i} className="flex items-start gap-2 text-[13px] text-zinc-700">
                    <span aria-hidden className="mt-[7px] h-[3px] w-3 shrink-0 bg-[#4338ca]/50" />
                    {i}
                  </li>
                ))}
              </ul>
              <Link
                href="/contact"
                className="mt-7 rounded-[4px] border border-zinc-300 bg-white px-4 py-2.5 text-center text-[13.5px] font-medium text-zinc-800 transition-colors hover:border-[#4338ca] hover:text-[#4338ca]"
              >
                {t.cta}
              </Link>
            </div>
          ))}
        </div>

        <div className="mt-14 max-w-2xl">
          <h3 className="text-[15px] font-semibold text-zinc-900">Why no price table?</h3>
          <p className="mt-2 text-[13.5px] leading-relaxed text-zinc-600">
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
