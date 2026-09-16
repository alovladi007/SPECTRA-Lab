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
    'No known HIGH/CRITICAL CVEs in shipped images',
    'Every image is Trivy-scanned before it is pushed, so the gate protects the registry and not just the deploy. Base-OS packages are patched at build time, and an SPDX SBOM is published with each release.',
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
      <section className="mx-auto max-w-6xl px-6 pb-4 pt-16">
        <SectionHead
          kicker="Security & compliance"
          title="Built like the audit is tomorrow."
          lede="Labs live under GxP, export control, and customer audits. SPECTRA-Lab treats the controls as architecture, not paperwork — below is the mechanism behind each claim."
        />
      </section>

      <section className="mx-auto max-w-6xl px-6 py-12">
        <div className="overflow-hidden rounded-md border border-[#e7e4dc]">
          {ROWS.map(([area, claim, how], i) => (
            <div
              key={area}
              className={`grid grid-cols-1 gap-3 p-6 md:grid-cols-[180px_1fr_1.4fr] md:gap-8 ${
                i % 2 ? 'bg-white' : 'bg-[#fbfaf7]'
              }`}
            >
              <p className="text-[11px] font-medium uppercase tracking-[0.16em] text-zinc-500">{area}</p>
              <p className="text-[14.5px] font-semibold leading-snug text-zinc-900">{claim}</p>
              <p className="text-[13px] leading-relaxed text-zinc-600">{how}</p>
            </div>
          ))}
        </div>
        <p className="mt-4 text-[12.5px] text-zinc-500">
          The platform is self-hosted; formal certifications (e.g., SOC 2) are
          an organizational program of the operating lab, not a property we
          claim on its behalf.
        </p>
        <div className="mt-10">
          <Link
            href="/contact"
            className="rounded-[4px] bg-[#4338ca] px-5 py-2.5 text-[13.5px] font-medium text-white transition-colors hover:bg-[#3730a3]"
          >
            Talk to us about your audit posture
          </Link>
        </div>
      </section>
    </PageShell>
  )
}
