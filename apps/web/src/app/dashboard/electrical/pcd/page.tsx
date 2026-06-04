import { PCDMeasurement } from '../advanced/page'
import { DemoBanner } from '@/components/DemoBanner'

export default function PCDPage() {
  return (
    <>
      <DemoBanner message="Demo data — no photoconductance-decay (PCD) backend is deployed; the data shown is generated locally for illustration." />
      <PCDMeasurement />
    </>
  )
}
