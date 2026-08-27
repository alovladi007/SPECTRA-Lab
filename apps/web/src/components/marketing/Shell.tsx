'use client'

/**
 * Marketing shell (public site) — nav + footer shared by /, /platform,
 * /security, /pricing, /contact.
 *
 * Design system: light industrial catalog. Warm off-white page
 * (#faf9f7), alternating warm-gray section bands (#f1efe9), pure-white
 * cards with hairline borders (#e7e4dc), near-black ink, ONE indigo
 * accent for primary actions and micro-marks. Small-caps kickers,
 * monospace for SKUs and numerals. The app behind /login keeps its own
 * look; these tokens are marketing-only.
 */

import Link from 'next/link'
import { usePathname } from 'next/navigation'

export const INK = '#17181c'
export const ACCENT = '#4338ca'

const NAV = [
  { href: '/platform', label: 'Platform' },
  { href: '/security', label: 'Security' },
  { href: '/pricing', label: 'Pricing' },
  { href: '/contact', label: 'Contact' },
]

export function Wordmark() {
  return (
    <span className="flex items-center gap-2.5">
      {/* Spectral mark: five bars, the brand's one flourish. */}
      <svg width="22" height="18" viewBox="0 0 22 18" aria-hidden>
        {['#4338ca', '#0891b2', '#059669', '#d97706', '#dc2626'].map((c, i) => (
          <rect key={c} x={i * 4.5} y={i % 2 ? 3 : 0} width="3" height={i % 2 ? 12 : 18} rx="1" fill={c} opacity="0.9" />
        ))}
      </svg>
      <span className="leading-none">
        <span className="block text-[15px] font-bold tracking-tight text-zinc-900">SPECTRA-LAB</span>
        <span className="mt-0.5 block text-[9px] font-medium uppercase tracking-[0.22em] text-zinc-500">
          Characterization &amp; Process
        </span>
      </span>
    </span>
  )
}

export function MarketingNav() {
  const pathname = usePathname()
  return (
    <header className="sticky top-0 z-50 border-b border-[#e7e4dc] bg-[#faf9f7]/95 backdrop-blur">
      <nav className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
        <Link href="/"><Wordmark /></Link>
        <div className="hidden items-center gap-7 md:flex">
          {NAV.map((item) => (
            <Link
              key={item.href}
              href={item.href}
              className={`text-[13.5px] transition-colors ${
                pathname === item.href ? 'font-medium text-zinc-900' : 'text-zinc-600 hover:text-zinc-900'
              }`}
            >
              {item.label}
            </Link>
          ))}
          <Link
            href="/login"
            className="text-[13.5px] text-zinc-600 transition-colors hover:text-zinc-900"
          >
            Sign in
          </Link>
        </div>
        <Link
          href="/contact"
          className="rounded-[4px] bg-[#4338ca] px-4 py-2 text-[13.5px] font-medium text-white transition-colors hover:bg-[#3730a3]"
        >
          Request a pilot
        </Link>
      </nav>
    </header>
  )
}

const FOOTER_COLS: Array<{ title: string; rows: Array<[string, string, string?]> }> = [
  {
    title: 'Methods',
    rows: [
      ['Electrical', '/platform', '10'],
      ['Optical', '/platform', '5'],
      ['Structural', '/platform', '6'],
      ['Chemical', '/platform', '6'],
      ['All methods', '/platform', '27'],
    ],
  },
  {
    title: 'Platform',
    rows: [
      ['Process modules', '/platform', '7'],
      ['SPC & ML', '/platform'],
      ['LIMS & ELN', '/platform'],
      ['Security', '/security'],
    ],
  },
  {
    title: 'Company',
    rows: [
      ['Pricing', '/pricing'],
      ['Contact', '/contact'],
      ['Sign in', '/login'],
      ['GitHub', 'https://github.com/alovladi007/SPECTRA-Lab'],
    ],
  },
]

export function MarketingFooter() {
  return (
    <footer className="border-t border-[#e7e4dc] bg-[#faf9f7]">
      <div className="mx-auto max-w-6xl px-6 py-14">
        <div className="flex flex-col justify-between gap-12 lg:flex-row">
          <div className="max-w-xs">
            <Wordmark />
            <p className="mt-4 text-[13px] leading-relaxed text-zinc-600">
              SPECTRA-Lab is the system of record for semiconductor labs —
              characterization, process control, SPC, and LIMS on one schema,
              deployed in your cloud or on-prem.
            </p>
            <div className="mt-5 space-y-1 text-[13px]">
              <p className="flex gap-3">
                <span className="w-12 text-zinc-500">Pilots</span>
                <a className="text-zinc-800 hover:text-zinc-950" href="mailto:alovladi@gmail.com">
                  alovladi@gmail.com
                </a>
              </p>
              <p className="flex gap-3">
                <span className="w-12 text-zinc-500">Source</span>
                <a
                  className="text-zinc-800 hover:text-zinc-950"
                  href="https://github.com/alovladi007/SPECTRA-Lab"
                  target="_blank"
                  rel="noreferrer"
                >
                  github.com/alovladi007
                </a>
              </p>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-10 sm:grid-cols-3">
            {FOOTER_COLS.map((col) => (
              <div key={col.title}>
                <p className="mb-3 text-[11px] font-medium uppercase tracking-[0.18em] text-zinc-500">
                  {col.title}
                </p>
                <ul className="space-y-2">
                  {col.rows.map(([label, href, count]) => (
                    <li key={label} className="flex items-baseline justify-between gap-6 text-[13px]">
                      {href.startsWith('http') ? (
                        <a className="text-zinc-700 hover:text-zinc-950" href={href} target="_blank" rel="noreferrer">
                          {label}
                        </a>
                      ) : (
                        <Link className="text-zinc-700 hover:text-zinc-950" href={href}>
                          {label}
                        </Link>
                      )}
                      {count && <span className="font-mono text-[11px] text-zinc-400">{count}</span>}
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </div>

        <div className="mt-12 border-t border-[#e7e4dc] pt-5">
          <p className="max-w-3xl text-[11.5px] leading-relaxed text-zinc-500">
            Capability and coverage figures on this site describe the current
            open codebase and are verifiable in the repository. They do not
            form part of any contract; pilot proposals state their own scope.
          </p>
          <div className="mt-4 flex flex-col justify-between gap-2 text-[11.5px] text-zinc-500 sm:flex-row">
            <p>© {new Date().getFullYear()} SPECTRA-Lab. All rights reserved.</p>
            <p>Built for labs that measure things properly.</p>
          </div>
        </div>
      </div>
    </footer>
  )
}

export function PageShell({ children }: { children: React.ReactNode }) {
  return (
    <div className="min-h-screen bg-[#faf9f7] text-zinc-800 antialiased">
      <MarketingNav />
      <main>{children}</main>
      <MarketingFooter />
    </div>
  )
}

/** Section header: small-caps kicker + ink title + optional lede. */
export function SectionHead({
  kicker,
  title,
  lede,
}: {
  kicker: string
  title: string
  lede?: string
}) {
  return (
    <div className="max-w-2xl">
      <p className="text-[11px] font-medium uppercase tracking-[0.2em] text-zinc-500">{kicker}</p>
      <h2 className="mt-3 text-[1.75rem] font-semibold leading-tight tracking-tight text-zinc-900 sm:text-3xl">
        {title}
      </h2>
      {lede && <p className="mt-4 text-[15px] leading-relaxed text-zinc-600">{lede}</p>}
    </div>
  )
}
