// Exercise the same IC-CAP parser and numerical functions as the React workbench.
import { createInterface } from 'node:readline'
import {
  inspectBlock,
  skyPair,
} from '../../apps/web/src/app/dashboard/research/skyModel.ts'

for await (const line of createInterface({ input: process.stdin })) {
  const measured = skyPair(JSON.parse(line))
  const analyses = measured.output.map(inspectBlock)
  process.stdout.write(JSON.stringify({ measured, analyses }) + '\n')
}
