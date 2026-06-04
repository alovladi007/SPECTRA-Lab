import Session9XRDInterface from '../session9_xrd_ui_components'
import { DemoBanner } from '@/components/DemoBanner'

export default function XRDPage() {
  return (
    <>
      <DemoBanner message="Demo data — no XRD backend is deployed; the diffraction pattern shown is generated locally for illustration." />
      <Session9XRDInterface />
    </>
  )
}
