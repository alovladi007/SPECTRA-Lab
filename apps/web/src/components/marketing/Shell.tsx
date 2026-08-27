'use client'

/**
 * Marketing shell (public site) — nav + footer shared by /, /platform,
 * /security, /pricing, /contact.
 *
 * Design system: precision-industrial dark. Near-black canvas, warm
 * neutral text, ONE spectral accent (the thin chromatic rule — it's the
 * brand name) used sparingly. Typography-led; no gradient washes, no
 * glass cards, no emoji.
 */

import Link from 'next/link'
import { usePathname } from 'next/navigation'

const NAV = [
  { href: '/platform', label: 'Platform' },
  { href: '/security', label: 'Security' },
  { href: '/pricing', label: 'Pricing' },
  { href: '/contact', label: 'Contact' },
]

/** The brand signature: a 2px chromatic rule. Used once per page. */
export function SpectralRule({ className = '' }: { className?: string }) {
  return (
    <div
      aria-hidden
      className={`h-[2px] w-full ${className}`}
      style={{
        background:
          'linear-gradient(90deg, #6366f1 0%, #22d3ee 28%, #34d399 52%, #fbbf24 76%, #f87171 100%)',
      }}
    />
  )
}

export function Wordmark({ light = false }: { light?: boolean }) {
  return (
    <span className={`font-semibold tracking-tight ${light ? 'text-white' : 'text-zinc-900'}`}>
      SPECTRA<span className="text-zinc-500">·</span>LAB
    </span>
  )
}

export function MarketingNav() {
  const pathname = usePathname()
  return (
    <header className="sticky top-0 z-50 border-b border-white/10 bg-[#0b0d12]/90 backdrop-blur">
      <nav className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
        <Link href="/" className="text-[15px]">
          <Wordmark light />
        </Link>
        <div className="hidden items-center gap-8 md:flex">
          {NAV.map((item) => (
            <Link
              key={item.href}
              href={item.href}
              className={`text-sm transition-colors ${
                pathname === item.href ? 'text-white' : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {item.label}
            </Link>
          ))}
        </div>
        <div className="flex items-center gap-3">
          <Link
            href="/login"
            className="rounded-md border border-white/15 px-3.5 py-1.5 text-sm text-zinc-200 transition-colors hover:border-white/30 hover:text-white"
          >
            Sign in
          </Link>
          <Link
            href="/contact"
            className="hidden rounded-md bg-white px-3.5 py-1.5 text-sm font-medium text-zinc-900 transition-colors hover:bg-zinc-200 sm:block"
          >
            Request a pilot
          </Link>
        </div>
      </nav>
      <SpectralRule className="opacity-60" />
    </header>
  )
}

export function MarketingFooter() {
  return (
    <footer className="border-t border-white/10 bg-[#0b0d12]">
      <div className="mx-auto max-w-6xl px-6 py-12">
        <div className="flex flex-col justify-between gap-10 md:flex-row">
          <div className="max-w-xs">
            <Wordmark light />
            <p className="mt-3 text-sm leading-relaxed text-zinc-500">
              Semiconductor characterization, process control, and LIMS —
              one platform, deployed in your cloud or on-prem.
            </p>
          </div>
          <div className="grid grid-cols-2 gap-10 text-sm sm:grid-cols-3">
            <div>
              <p className="mb-3 font-medium text-zinc-300">Product</p>
              <ul className="space-y-2 text-zinc-500">
                <li><Link className="hover:text-zinc-300" href="/platform">Platform</Link></li>
                <li><Link className="hover:text-zinc-300" href="/security">Security</Link></li>
                <li><Link className="hover:text-zinc-300" href="/pricing">Pricing</Link></li>
              </ul>
            </div>
            <div>
              <p className="mb-3 font-medium text-zinc-300">Company</p>
              <ul className="space-y-2 text-zinc-500">
                <li><Link className="hover:text-zinc-300" href="/contact">Contact</Link></li>
                <li>
                  <a
                    className="hover:text-zinc-300"
                    href="https://github.com/alovladi007/SPECTRA-Lab"
                    target="_blank"
                    rel="noreferrer"
                  >
                    GitHub
                  </a>
                </li>
              </ul>
            </div>
            <div>
              <p className="mb-3 font-medium text-zinc-300">Access</p>
              <ul className="space-y-2 text-zinc-500">
                <li><Link className="hover:text-zinc-300" href="/login">Sign in</Link></li>
                <li><Link className="hover:text-zinc-300" href="/contact">Request a pilot</Link></li>
              </ul>
            </div>
          </div>
        </div>
        <div className="mt-12 flex flex-col items-start justify-between gap-4 border-t border-white/10 pt-6 text-xs text-zinc-600 sm:flex-row">
          <p>© {new Date().getFullYear()} SPECTRA-Lab. All rights reserved.</p>
          <p>Built for labs that measure things properly.</p>
        </div>
      </div>
    </footer>
  )
}

export function PageShell({ children }: { children: React.ReactNode }) {
  return (
    <div className="min-h-screen bg-[#0b0d12] text-zinc-200 antialiased">
      <MarketingNav />
      <main>{children}</main>
      <MarketingFooter />
    </div>
  )
}

/** Section header used across pages: kicker + title + optional lede. */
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
      <p className="text-[13px] font-medium uppercase tracking-[0.18em] text-zinc-500">{kicker}</p>
      <h2 className="mt-2 text-3xl font-semibold tracking-tight text-white sm:text-4xl">{title}</h2>
      {lede && <p className="mt-4 text-base leading-relaxed text-zinc-400">{lede}</p>}
    </div>
  )
}
