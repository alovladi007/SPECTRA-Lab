import type { MicroscopyStudy } from './microscopyModel'

// Write one uncompressed, 8-bit grayscale IFD. Store the measured field and
// window coordinates separately so the ROI and annotations never alter pixels.
export function omeTiff(study: MicroscopyStudy): ArrayBuffer {
  const { image, source, settings } = study
  const SIZE = study.regions[0].size
  const WINDOW = study.regions[study.regions.length - 1].size
  const pixels = Uint8Array.from(atob(image.pixels), (c) => c.charCodeAt(0))
  const description = [
    source.title,
    source.authors,
    source.version,
    'https://doi.org/' + source.doi,
    source.license,
    source.licenseUrl,
    source.changes,
    image.condition,
    image.path +
      ' from column ' +
      image.x +
      ', row ' +
      image.y +
      ' (zero based).',
    'Original intensities at 0 and 255 are ' +
      image.low +
      ' and ' +
      image.high +
      '.',
    'Pixel SHA-256 ' + image.pixelsSha256,
  ]
    .join('\n')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
  const xml = new TextEncoder().encode(
    [
      '<?xml version="1.0" encoding="UTF-8"?>',
      '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" Creator="SPECTRA">',
      '<Image ID="Image:0" Name="HAADF-STEM ' + image.id + '">',
      '<Description>' + description + '</Description>',
      '<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint8" SizeX="' +
        SIZE +
        '" SizeY="' +
        SIZE +
        '" SizeZ="1" SizeC="1" SizeT="1"',
      'PhysicalSizeX="' +
        image.pitchNm +
        '" PhysicalSizeXUnit="nm" PhysicalSizeY="' +
        image.pitchNm +
        '" PhysicalSizeYUnit="nm">',
      '<Channel ID="Channel:0:0" SamplesPerPixel="1" Name="HAADF"/>',
      '<TiffData IFD="0" PlaneCount="1"/></Pixels><ROIRef ID="ROI:0"/></Image>',
      '<ROI ID="ROI:0" Name="Analysis window"><Union>',
      '<Rectangle ID="Shape:0" X="' +
        settings.x +
        '" Y="' +
        settings.y +
        '" Width="' +
        WINDOW +
        '" Height="' +
        WINDOW +
        '"/>',
      '</Union></ROI></OME>\0',
    ].join('\n'),
  )
  const count = 13
  const resolution = 8 + 2 + 12 * count + 4
  const metadata = resolution + 8
  const offset = metadata + xml.length + (xml.length % 2)
  const data = new ArrayBuffer(offset + pixels.length)
  const view = new DataView(data)
  view.setUint16(0, 0x4949, true)
  view.setUint16(2, 42, true)
  view.setUint32(4, 8, true)
  view.setUint16(8, count, true)
  let cursor = 10
  function entry(tag: number, kind: number, value: number, length = 1) {
    view.setUint16(cursor, tag, true)
    view.setUint16(cursor + 2, kind, true)
    view.setUint32(cursor + 4, length, true)
    view.setUint32(cursor + 8, value, true)
    cursor += 12
  }
  entry(256, 4, SIZE)
  entry(257, 4, SIZE)
  entry(258, 3, 8)
  entry(259, 3, 1)
  entry(262, 3, 1)
  entry(270, 2, metadata, xml.length)
  entry(273, 4, offset)
  entry(277, 3, 1)
  entry(278, 4, SIZE)
  entry(279, 4, pixels.length)
  entry(282, 5, resolution)
  entry(283, 5, resolution)
  entry(296, 3, 3)
  // Standard TIFF readers use pixels per centimeter. OME retains the full
  // nm calibration in both axes as recorded in the DM3 or DM4 image.
  view.setUint32(resolution, Math.round(1e7 / image.pitchNm), true)
  view.setUint32(resolution + 4, 1, true)
  new Uint8Array(data, metadata, xml.length).set(xml)
  new Uint8Array(data, offset).set(pixels)
  return data
}
