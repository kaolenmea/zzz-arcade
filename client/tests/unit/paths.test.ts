import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { resolveBackendLaunchSpec } from '../../src/main/paths'

describe('resolveBackendLaunchSpec', () => {
  it('prioritizes ZZZ_ARCADE_BACKEND override and appends --client-pid and --language', () => {
    const spec = resolveBackendLaunchSpec({
      isPackaged: true,
      resourcesPath: '/app/resources',
      appPath: '/repo/client',
      pid: 4242,
      language: 'zh',
      platform: 'linux',
      env: {
        ZZZ_ARCADE_BACKEND: JSON.stringify(['/usr/bin/node', '/tmp/fake-backend.mjs'])
      }
    })
    expect(spec.command).toBe('/usr/bin/node')
    expect(spec.args).toEqual(['/tmp/fake-backend.mjs', '--client-pid', '4242', '--language', 'zh'])
  })

  it('throws when ZZZ_ARCADE_BACKEND is invalid', () => {
    expect(() =>
      resolveBackendLaunchSpec({
        isPackaged: false,
        resourcesPath: '/r',
        appPath: '/repo/client',
        pid: 1,
        language: 'zh',
        platform: 'linux',
        env: { ZZZ_ARCADE_BACKEND: 'not-json' }
      })
    ).toThrow()

    expect(() =>
      resolveBackendLaunchSpec({
        isPackaged: false,
        resourcesPath: '/r',
        appPath: '/repo/client',
        pid: 1,
        language: 'zh',
        platform: 'linux',
        env: { ZZZ_ARCADE_BACKEND: '[]' }
      })
    ).toThrow()
  })

  it('resolves packaged backend binary under resourcesPath/backend', () => {
    const spec = resolveBackendLaunchSpec({
      isPackaged: true,
      resourcesPath: '/install/resources',
      appPath: '/install/resources/app.asar',
      pid: 999,
      language: 'en',
      platform: 'win32',
      env: {}
    })
    expect(spec.command).toBe(path.join('/install/resources', 'backend', 'zzz-arcade-backend.exe'))
    expect(spec.args).toEqual(['--client-pid', '999', '--language', 'en'])
  })

  it('resolves source development python backend with cwd and PYTHONPATH', () => {
    const spec = resolveBackendLaunchSpec({
      isPackaged: false,
      resourcesPath: '/unused',
      appPath: '/repo/client',
      pid: 777,
      language: 'ja',
      platform: 'linux',
      env: {}
    })
    expect(spec.command).toBe('python3')
    expect(spec.args).toEqual(['-m', 'zzz_arcade.backend', '--client-pid', '777', '--language', 'ja'])
    expect(spec.cwd).toBe(path.resolve('/repo/client', '..'))
    expect(spec.env.PYTHONPATH).toBe(path.join(path.resolve('/repo/client', '..'), 'src'))

    const winSpec = resolveBackendLaunchSpec({
      isPackaged: false,
      resourcesPath: '/unused',
      appPath: '/repo/client',
      pid: 888,
      language: 'ko',
      platform: 'win32',
      env: { ZZZ_ARCADE_PYTHON: 'C:\\Python312\\python.exe' }
    })
    expect(winSpec.command).toBe('C:\\Python312\\python.exe')
  })
})
