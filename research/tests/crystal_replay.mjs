// Stream the actual Studio predictors for check_crystal_replay.py.
// No targets or reference scores are provided to the JavaScript predictors.
import { createReadStream, readFileSync, writeSync } from 'node:fs'
import { createInterface } from 'node:readline'
import {
  predict,
  compositionOnly,
} from '../../apps/web/src/app/dashboard/research/crystal.ts'

const read = (name) =>
  JSON.parse(
    readFileSync(
      new URL(
        '../../services/analysis/app/research/atlas/' + name + '.json',
        import.meta.url,
      ),
    ),
  )
const net = read('ensemble')
const blind = read('blind')
const buffer = Buffer.alloc(4096 * 6 * 8)
let offset = 0
function flush() {
  for (let i = 0; i < offset; ) i += writeSync(1, buffer, i, offset - i)
  offset = 0
}
const lines = createInterface({
  input: createReadStream(process.argv[2], { encoding: 'utf8' }),
  crlfDelay: Infinity,
})
for await (const line of lines) {
  const fields = line.split('\t')
  if (fields.length !== 2)
    throw new Error('Expected a formula and a space group')
  const [key, group] = fields
  for (const result of [
    predict(net, key, Number(group)),
    compositionOnly(net, blind, key),
  ]) {
    for (let i = 0; i < 3; i++) {
      buffer.writeDoubleLE(result === null ? NaN : result[i].mean, offset)
      offset += 8
    }
  }
  if (offset === buffer.length) flush()
}
flush()
