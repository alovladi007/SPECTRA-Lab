'use client'

/** Contact page. Honest mechanics: composing an email is the one contact
 *  path that actually works without a CRM backend — so the form builds a
 *  well-structured mailto draft rather than posting into a void. */

import { useMemo, useState } from 'react'
import { PageShell, SectionHead } from '@/components/marketing/Shell'

const CONTACT_EMAIL = 'alovladi@gmail.com'

export default function ContactPage() {
  const [name, setName] = useState('')
  const [org, setOrg] = useState('')
  const [interest, setInterest] = useState('Pilot — first method')
  const [message, setMessage] = useState('')

  const mailto = useMemo(() => {
    const subject = `SPECTRA-Lab — ${interest}${org ? ` (${org})` : ''}`
    const body = [
      message || 'Tell us about your lab, instruments, and what you want to prove first.',
      '',
      '—',
      name && `Name: ${name}`,
      org && `Organization: ${org}`,
      `Interest: ${interest}`,
    ]
      .filter(Boolean)
      .join('\n')
    return `mailto:${CONTACT_EMAIL}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`
  }, [name, org, interest, message])

  return (
    <PageShell>
      <section className="mx-auto max-w-6xl px-6 pb-4 pt-20">
        <SectionHead
          kicker="Contact"
          title="Start with one method."
          lede="The best first conversation is specific: which instrument, which measurement, and what a successful pilot would prove. Thirty minutes is usually enough to scope it."
        />
      </section>

      <section className="mx-auto max-w-6xl px-6 py-14">
        <div className="grid grid-cols-1 gap-12 lg:grid-cols-[1fr_0.8fr]">
          <div className="rounded-xl border border-white/10 bg-[#0e1117] p-8">
            <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
              <label className="block">
                <span className="text-sm text-zinc-400">Your name</span>
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="mt-1.5 w-full rounded-md border border-white/15 bg-[#101319] px-3 py-2.5 text-sm text-white outline-none transition-colors placeholder:text-zinc-600 focus:border-white/40"
                  placeholder="Dr. Ada Park"
                />
              </label>
              <label className="block">
                <span className="text-sm text-zinc-400">Organization</span>
                <input
                  value={org}
                  onChange={(e) => setOrg(e.target.value)}
                  className="mt-1.5 w-full rounded-md border border-white/15 bg-[#101319] px-3 py-2.5 text-sm text-white outline-none transition-colors placeholder:text-zinc-600 focus:border-white/40"
                  placeholder="University nanofab, foundry, R&D lab…"
                />
              </label>
            </div>
            <label className="mt-5 block">
              <span className="text-sm text-zinc-400">What are you looking at?</span>
              <select
                value={interest}
                onChange={(e) => setInterest(e.target.value)}
                className="mt-1.5 w-full rounded-md border border-white/15 bg-[#101319] px-3 py-2.5 text-sm text-white outline-none transition-colors focus:border-white/40"
              >
                <option>Pilot — first method</option>
                <option>Full lab deployment</option>
                <option>Multi-site / regulated environment</option>
                <option>Something else</option>
              </select>
            </label>
            <label className="mt-5 block">
              <span className="text-sm text-zinc-400">Message</span>
              <textarea
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                rows={5}
                className="mt-1.5 w-full rounded-md border border-white/15 bg-[#101319] px-3 py-2.5 text-sm text-white outline-none transition-colors placeholder:text-zinc-600 focus:border-white/40"
                placeholder="Instruments, methods, timeline — whatever matters."
              />
            </label>
            <a
              href={mailto}
              className="mt-6 inline-block rounded-md bg-white px-5 py-2.5 text-sm font-medium text-zinc-900 transition-colors hover:bg-zinc-200"
            >
              Compose email
            </a>
            <p className="mt-3 text-[13px] text-zinc-600">
              Opens a pre-filled draft in your mail client — nothing is sent
              until you hit send.
            </p>
          </div>

          <div className="space-y-8">
            <div>
              <h3 className="font-medium text-white">Prefer email directly?</h3>
              <a href={`mailto:${CONTACT_EMAIL}`} className="mt-1 block font-mono text-sm text-zinc-400 hover:text-white">
                {CONTACT_EMAIL}
              </a>
            </div>
            <div>
              <h3 className="font-medium text-white">What a pilot looks like</h3>
              <ol className="mt-3 space-y-3 text-sm leading-relaxed text-zinc-400">
                <li><span className="font-mono text-zinc-600">01 · </span>Scoping call: pick the method, the instrument, and the success metric.</li>
                <li><span className="font-mono text-zinc-600">02 · </span>Deploy to your cluster or on-prem hardware with sealed secrets.</li>
                <li><span className="font-mono text-zinc-600">03 · </span>Wire the first method end to end — raw data to signed record.</li>
                <li><span className="font-mono text-zinc-600">04 · </span>Review against the metric; expand on evidence, or walk away clean.</li>
              </ol>
            </div>
          </div>
        </div>
      </section>
    </PageShell>
  )
}
