import { EBICMappingComplete } from '../advanced/page'
import { DemoBanner } from '@/components/DemoBanner'

export default function EBICPage() {
  return (
    <>
      <DemoBanner message="Demo data — no EBIC backend is deployed; the map shown is generated locally for illustration." />
      <EBICMappingComplete />
    </>
  )
}
