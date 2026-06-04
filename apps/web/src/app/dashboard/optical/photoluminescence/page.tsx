import { PhotoluminescenceInterface } from '../session8-ui'
import { DemoBanner } from '@/components/DemoBanner'

export default function PhotoluminescencePage() {
  return (
    <>
      <DemoBanner message="Demo data — no photoluminescence backend is deployed; the spectra shown are generated locally for illustration." />
      <PhotoluminescenceInterface />
    </>
  )
}
