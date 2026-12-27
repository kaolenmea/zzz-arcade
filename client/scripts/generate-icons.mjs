import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { Resvg } from '@resvg/resvg-js'

const __dirname = dirname(fileURLToPath(import.meta.url))
const resourcesDir = resolve(__dirname, '../resources')
const svgPath = resolve(resourcesDir, 'icon.svg')
const pngPath = resolve(resourcesDir, 'icon.png')
const icoPath = resolve(resourcesDir, 'icon.ico')

const svg = readFileSync(svgPath, 'utf-8')

function renderSize(size) {
  const resvg = new Resvg(svg, {
    fitTo: { mode: 'width', value: size }
  })
  const rendered = resvg.render()
  return {
    width: rendered.width,
    height: rendered.height,
    png: Buffer.from(rendered.asPng()),
    rgba: rendered.pixels
  }
}

function rgbaToIcoDib(width, height, rgba) {
  const header = Buffer.alloc(40)
  const xorSize = width * height * 4
  const andRowStride = Math.ceil(width / 32) * 4
  const andSize = andRowStride * height

  header.writeUInt32LE(40, 0) // biSize
  header.writeInt32LE(width, 4) // biWidth
  header.writeInt32LE(height * 2, 8) // biHeight (XOR + AND)
  header.writeUInt16LE(1, 12) // biPlanes
  header.writeUInt16LE(32, 14) // biBitCount
  header.writeUInt32LE(0, 16) // biCompression (BI_RGB)
  header.writeUInt32LE(xorSize + andSize, 20) // biSizeImage

  const xorBuf = Buffer.alloc(xorSize)
  const andBuf = Buffer.alloc(andSize)

  for (let y = 0; y < height; y++) {
    const srcRow = height - 1 - y
    for (let x = 0; x < width; x++) {
      const srcIdx = (srcRow * width + x) * 4
      const dstIdx = (y * width + x) * 4
      const r = rgba[srcIdx]
      const g = rgba[srcIdx + 1]
      const b = rgba[srcIdx + 2]
      const a = rgba[srcIdx + 3]

      xorBuf[dstIdx] = b
      xorBuf[dstIdx + 1] = g
      xorBuf[dstIdx + 2] = r
      xorBuf[dstIdx + 3] = a

      if (a === 0) {
        const byteOffset = y * andRowStride + (x >> 3)
        andBuf[byteOffset] |= 0x80 >> (x & 7)
      }
    }
  }

  return Buffer.concat([header, xorBuf, andBuf])
}

function buildIco(sizes) {
  const entries = sizes.map((size) => {
    const img = renderSize(size)
    const data = size >= 256 ? img.png : rgbaToIcoDib(img.width, img.height, img.rgba)
    return { size, data }
  })

  const header = Buffer.alloc(6)
  header.writeUInt16LE(0, 0) // Reserved
  header.writeUInt16LE(1, 2) // ICO type
  header.writeUInt16LE(entries.length, 4)

  const dir = Buffer.alloc(entries.length * 16)
  let offset = header.length + dir.length

  entries.forEach((entry, index) => {
    const pos = index * 16
    dir.writeUInt8(entry.size >= 256 ? 0 : entry.size, pos)
    dir.writeUInt8(entry.size >= 256 ? 0 : entry.size, pos + 1)
    dir.writeUInt8(0, pos + 2)
    dir.writeUInt8(0, pos + 3)
    dir.writeUInt16LE(1, pos + 4)
    dir.writeUInt16LE(32, pos + 6)
    dir.writeUInt32LE(entry.data.length, pos + 8)
    dir.writeUInt32LE(offset, pos + 12)
    offset += entry.data.length
  })

  return Buffer.concat([header, dir, ...entries.map((e) => e.data)])
}

const mainPng = renderSize(512).png
writeFileSync(pngPath, mainPng)

const icoSizes = [16, 24, 32, 48, 64, 128, 256]
const icoBuffer = buildIco(icoSizes)
writeFileSync(icoPath, icoBuffer)

console.log(`Generated ${pngPath} (${mainPng.length} bytes)`)
console.log(`Generated ${icoPath} (${icoBuffer.length} bytes, sizes: ${icoSizes.join(', ')})`)
