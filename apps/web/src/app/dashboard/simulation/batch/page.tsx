"use client"

import dynamic from 'next/dynamic'
import { DemoBanner } from '@/components/DemoBanner'

// Dynamically import the component to avoid SSR issues
const BatchJobMES = dynamic(
  () => import('@/components/manufacturing/BatchJobMES'),
  { ssr: false }
)

export default function BatchJobPage() {
  return (
    <>
      <DemoBanner message="Demo data — no batch-job-orchestration backend exists yet; the job list is illustrative." />
      <BatchJobMES />
    </>
  )
}
