import { describe, expect, it } from 'vitest'
import type { GameInfo } from '@shared/protocol'
import { parseBackendEvent, validateClientCommand } from '@shared/validation'

const GAMES: GameInfo[] = [
  {
    id: 'mach25',
    name: '25 马赫',
    subtitle: '全成就自动游玩 · 5 车 30 项成就',
    description: 'desc',
    supportedPages: '电玩店卡带',
    defaultRounds: 80,
    minRounds: 1,
    maxRounds: 200
  }
]

describe('parseBackendEvent', () => {
  it('parses every valid protocol v1 event', () => {
    expect(
      parseBackendEvent(
        JSON.stringify({
          type: 'hello',
          protocol: 1,
          version: '0.2.0',
          logDir: 'C:\\logs',
          games: GAMES
        })
      ).type
    ).toBe('hello')

    expect(
      parseBackendEvent(
        JSON.stringify({
          type: 'checks',
          admin: { state: 'ok', text: '已获取' },
          ocr: { state: 'loading', text: '加载中' },
          window: { state: 'fail', text: '未检测到' }
        })
      ).type
    ).toBe('checks')

    expect(
      parseBackendEvent(
        JSON.stringify({
          type: 'run',
          state: 'armed',
          gameId: 'mach25',
          summary: '等待 F9'
        })
      ).type
    ).toBe('run')

    expect(parseBackendEvent(JSON.stringify({ type: 'progress_reset' }))).toEqual({
      type: 'progress_reset'
    })

    expect(
      parseBackendEvent(JSON.stringify({ type: 'progress', label: '成就', done: 12, total: 30 }))
    ).toEqual({ type: 'progress', label: '成就', done: 12, total: 30 })

    expect(
      parseBackendEvent(
        JSON.stringify({ type: 'log', time: '12:00:00', level: 'warn', message: '注意' })
      ).type
    ).toBe('log')

    expect(
      parseBackendEvent(
        JSON.stringify({
          type: 'update',
          state: 'available',
          version: '0.3.0',
          canInstall: true,
          message: '发现新版本'
        })
      ).type
    ).toBe('update')
  })

  it('throws on malformed JSON, wrong protocol version, or invalid fields', () => {
    expect(() => parseBackendEvent('not json')).toThrow()
    expect(() => parseBackendEvent('[]')).toThrow()
    expect(() => parseBackendEvent('{"type":"unknown"}')).toThrow()
    expect(() =>
      parseBackendEvent(
        JSON.stringify({ type: 'hello', protocol: 2, version: '0.2.0', logDir: '/a', games: GAMES })
      )
    ).toThrow(/protocol version/)
    expect(() =>
      parseBackendEvent(
        JSON.stringify({
          type: 'checks',
          admin: { state: 'loading', text: '非法' },
          ocr: { state: 'ok', text: 'ok' },
          window: { state: 'ok', text: 'ok' }
        })
      )
    ).toThrow()
    expect(() =>
      parseBackendEvent(JSON.stringify({ type: 'progress', label: '局数', done: -1, total: 10 }))
    ).toThrow()
    expect(() =>
      parseBackendEvent(JSON.stringify({ type: 'progress', label: '局数', done: 0, total: 0 }))
    ).toThrow()
    expect(() =>
      parseBackendEvent(JSON.stringify({ type: 'log', time: '12:00:00', level: 'debug', message: 'x' }))
    ).toThrow()
  })
})

describe('validateClientCommand', () => {
  it('accepts whitelisted renderer commands and strips extra properties', () => {
    expect(validateClientCommand({ type: 'start', gameId: 'mach25', rounds: 80, extra: 1 }, GAMES)).toEqual({
      type: 'start',
      gameId: 'mach25',
      rounds: 80
    })
    expect(validateClientCommand({ type: 'stop', extra: true })).toEqual({ type: 'stop' })
    expect(validateClientCommand({ type: 'check_update' })).toEqual({ type: 'check_update' })
    expect(validateClientCommand({ type: 'install_update' })).toEqual({ type: 'install_update' })
  })

  it('rejects non-whitelisted commands (including shutdown) and invalid arguments', () => {
    expect(() => validateClientCommand(null)).toThrow()
    expect(() => validateClientCommand({ type: 'shutdown' })).toThrow(/not allowed/)
    expect(() => validateClientCommand({ type: 'exec', cmd: 'rm -rf' })).toThrow(/not allowed/)
    expect(() => validateClientCommand({ type: 'start', gameId: '', rounds: 10 }, GAMES)).toThrow()
    expect(() => validateClientCommand({ type: 'start', gameId: 'other', rounds: 10 }, GAMES)).toThrow()
    expect(() => validateClientCommand({ type: 'start', gameId: 'mach25', rounds: 0 }, GAMES)).toThrow()
    expect(() => validateClientCommand({ type: 'start', gameId: 'mach25', rounds: 201 }, GAMES)).toThrow()
    expect(() => validateClientCommand({ type: 'start', gameId: 'mach25', rounds: 10.5 }, GAMES)).toThrow()
  })
})
