'use client'

/** Security page — the section enterprise buyers actually read. Every
 *  claim maps to a mechanism in this repository. */

import Link from 'next/link'
import { PageShell, SectionHead } from '@/components/marketing/Shell'

const ROWS: Array<[string, string, string]> = [
  [
    'Tenant isolation',
    'PostgreSQL row-level security on all 91 organization-scoped tables',
    'Isolation is enforced by the database, not by remembering a WHERE clause. The application role cannot bypass RLS, and a CI audit fails the build if a new org-scoped table ships without a policy.',
  ],
  [
    'Electronic signatures',
    '21 CFR Part 11-style e-signatures on ELN entries',
    'Signature records capture signer, meaning, and timestamp; the audit trail is append-only.',
  ],
  [
    'Audit trail',
    'Every authenticated mutation writes an audit row',
    'Captured via SQLAlchemy event listeners with request context — not left to endpoint authors to remember.',
  ],
  [
    'Authentication',
    'Hardened password auth + optional enterprise SSO',
    'Bcrypt-hashed credentials, 15-minute access tokens with rotating refresh and server-side revocation, per-IP rate limiting, per-account lockout, and OIDC/Keycloak SSO when you bring your IdP.',
  ],
  [
    'Account lifecycle',
    'Reset, change-password, change-email, invitations, session revocation',
    'Single-use hashed tokens with strict expiry; email changes confirm against the new address; users can list and kill their own sessions.',
  ],
  [
    'Supply chain',
    'Zero HIGH/CRITICAL CVEs in shipped images',
    'Every release is Trivy-gated in CD; runtime images ship without package managers; SPDX SBOMs are published with each release.',
  ],
  [
    'Your infrastructure',
    'Deploys to your cluster — cloud or on-prem',
    'Kustomize manifests, sealed secrets, and a documented go-live runbook. Your data never has to leave your network.',
  ],
]

export default function SecurityPage() {
  return (
    <PageShell>
      <section className="mx-auto max-w-6xl px-6 pb-4 pt-20">
        <SectionHead
          kicker="Security & compliance"
          title="Built like the audit is tomorrow."
          lede="Labs live under GxP, export control, and customer audits. SPECTRA-Lab treats the controls as architecture, not paperwork — below is the mechanism behind each claim."
        />
      </section>

      <section className="mx-auto max-w-6xl px-6 py-14">
        <div className="overflow-hidden rounded-xl border border-white/10">
          {ROWS.map(([area, claim, how], i) => (
            <div
              key={area}
              className={`grid grid-cols-1 gap-3 p-6 md:grid-cols-[180px_1fr_1.4fr] md:gap-8 ${
                i % 2 ? 'bg-[#0e1117]' : 'bg-[#101319]'
              }`}
            >
              <p className="text-sm font-medium uppercase tracking-wide text-zinc-500">{area}</p>
              <p className="font-medium leading-snug text-white">{claim}</p>
              <p className="text-sm leading-relaxed text-zinc-400">{how}</p>
            </div>
          ))}
        </div>
        <p className="mt-4 text-[13px] text-zinc-600">
          The platform is self-hosted; formal certifications (e.g., SOC 2) are
          an organizational program of the operating lab, not a property we
          claim on its behalf.
        </p>
        <div className="mt-10">
          <Link
            href="/contact"
            className="rounded-md bg-white px-5 py-2.5 text-sm font-medium text-zinc-900 transition-colors hover:bg-zinc-200"
          >
            Talk to us about your audit posture
          </Link>
        </div>
      </section>
    </PageShell>
  )
}
