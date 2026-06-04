import { RamanInterface } from '../session8-ui'
import { DemoBanner } from '@/components/DemoBanner'

export default function RamanPage() {
  return (
    <>
      <DemoBanner message="Demo data — no Raman backend is deployed; the spectra shown are generated locally for illustration." />
      <RamanInterface />
    </>
  )
}
