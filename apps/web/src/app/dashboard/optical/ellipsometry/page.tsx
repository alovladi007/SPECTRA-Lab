import { EllipsometryInterface } from '../session8-ui'
import { DemoBanner } from '@/components/DemoBanner'

export default function EllipsometryPage() {
  return (
    <>
      <DemoBanner message="Demo data — no ellipsometry backend is deployed; the curves shown are generated locally for illustration." />
      <EllipsometryInterface />
    </>
  )
}
