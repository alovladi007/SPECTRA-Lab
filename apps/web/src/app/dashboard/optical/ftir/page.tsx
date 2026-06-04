import { FTIRInterface } from '../session7_optical_ui_components'
import { DemoBanner } from '@/components/DemoBanner'

export default function FTIRPage() {
  return (
    <>
      <DemoBanner message="Demo data — no FTIR backend is deployed; the spectra shown are generated locally for illustration." />
      <FTIRInterface />
    </>
  )
}
