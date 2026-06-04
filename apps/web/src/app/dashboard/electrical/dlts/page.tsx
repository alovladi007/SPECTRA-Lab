import { DLTSMeasurement } from '../session6-components'
import { DemoBanner } from '@/components/DemoBanner'

export default function DLTSPage() {
  return (
    <>
      <DemoBanner message="Demo data — no DLTS backend is deployed; the spectra shown are generated locally for illustration." />
      <DLTSMeasurement />
    </>
  )
}
