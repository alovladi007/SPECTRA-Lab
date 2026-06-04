import { UVVisNIRInterface } from '../session7_optical_ui_components'
import { DemoBanner } from '@/components/DemoBanner'

export default function UVVisNIRPage() {
  return (
    <>
      <DemoBanner message="Demo data — no UV-Vis-NIR backend is deployed; the spectra shown are generated locally for illustration." />
      <UVVisNIRInterface />
    </>
  )
}
