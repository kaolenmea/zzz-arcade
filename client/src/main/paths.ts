import path from 'node:path'

export interface BackendLaunchSpec {
  command: string
  args: string[]
  cwd?: string
  env: NodeJS.ProcessEnv
}

export interface ResolveBackendOptions {
  isPackaged: boolean
  resourcesPath: string
  appPath: string
  pid: number
  platform: NodeJS.Platform
  env: NodeJS.ProcessEnv
}

export function resolveBackendLaunchSpec(options: ResolveBackendOptions): BackendLaunchSpec {
  const { isPackaged, resourcesPath, appPath, pid, platform, env } = options
  const pidArgs = ['--client-pid', String(pid)]

  const override = env.ZZZ_ARCADE_BACKEND
  if (override !== undefined && override.length > 0) {
    let parsed: unknown
    try {
      parsed = JSON.parse(override)
    } catch (err) {
      throw new Error(
        `ZZZ_ARCADE_BACKEND 不是合法的 JSON 字符串数组：${err instanceof Error ? err.message : String(err)}`
      )
    }
    if (
      !Array.isArray(parsed) ||
      parsed.length === 0 ||
      !parsed.every((item) => typeof item === 'string' && item.length > 0)
    ) {
      throw new Error('ZZZ_ARCADE_BACKEND 必须为非空字符串数组')
    }
    const [command, ...rest] = parsed as string[]
    return {
      command,
      args: [...rest, ...pidArgs],
      env: { ...env }
    }
  }

  if (isPackaged) {
    const command = path.join(resourcesPath, 'backend', 'zzz-arcade-backend.exe')
    return {
      command,
      args: pidArgs,
      env: { ...env }
    }
  }

  const repoRoot = path.resolve(appPath, '..')
  const srcPath = path.join(repoRoot, 'src')
  const python = env.ZZZ_ARCADE_PYTHON || (platform === 'win32' ? 'python' : 'python3')
  const existingPythonPath = env.PYTHONPATH
  const pythonPath = existingPythonPath
    ? `${srcPath}${path.delimiter}${existingPythonPath}`
    : srcPath

  return {
    command: python,
    args: ['-m', 'zzz_arcade.backend', ...pidArgs],
    cwd: repoRoot,
    env: {
      ...env,
      PYTHONPATH: pythonPath
    }
  }
}
