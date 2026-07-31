# SPECTRA-Lab Web Frontend (Next.js 14)
# Multi-stage build producing a self-contained production image.

# ----------------------------------------------------------------------------
# Stage 1: install dependencies
# ----------------------------------------------------------------------------
FROM node:20-alpine AS deps
WORKDIR /app

# Install only what's needed to run npm/yarn — avoids surprise breakage from
# native modules that need build tools.
RUN apk add --no-cache libc6-compat

COPY package.json package-lock.json* ./
RUN npm ci --no-audit --no-fund

# ----------------------------------------------------------------------------
# Stage 2: build
# ----------------------------------------------------------------------------
FROM node:20-alpine AS builder
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .

# next.config.js sets output: 'standalone' — the build emits .next/standalone
# (the minimal server) and .next/static (assets). We copy only those into the
# runner image.
RUN npm run build

# ----------------------------------------------------------------------------
# Stage 3: runtime
# ----------------------------------------------------------------------------
FROM node:20-alpine AS runner
WORKDIR /app

ENV NODE_ENV=production
ENV PORT=3012
ENV HOSTNAME=0.0.0.0

# Release-gate hardening (v0.1.0 Trivy findings):
# - upgrade the alpine base packages (libssl3/libcrypto3 HIGHs);
# - remove npm + corepack from the runtime: the standalone server never
#   installs packages, and npm's BUNDLED node_modules (tar, sigstore,
#   glob, minimatch, …) carried 16 HIGH/CRITICAL findings of their own.
RUN apk --no-cache upgrade && \
    npm uninstall -g corepack || true && \
    rm -rf /usr/local/lib/node_modules /usr/local/bin/npm /usr/local/bin/npx /opt/yarn*

# Run as a non-root user.
RUN addgroup --system --gid 1001 nodejs && \
    adduser --system --uid 1001 nextjs

COPY --from=builder /app/public ./public
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static

USER nextjs
EXPOSE 3012

# server.js is the standalone entry that Next.js generates.
CMD ["node", "server.js"]
