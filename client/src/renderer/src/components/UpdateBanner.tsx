import type { ReactElement } from 'react'
import type { UpdateEvent } from '@shared/protocol'
import { SpinnerIcon } from './Icons'

interface UpdateBannerProps {
  update: UpdateEvent | null
  busy: boolean
  onInstallUpdate: () => void
}

export function UpdateBanner({
  update,
  busy,
  onInstallUpdate
}: UpdateBannerProps): ReactElement | null {
  if (
    !update ||
    (update.state !== 'available' &&
      update.state !== 'downloading' &&
      update.state !== 'installing')
  ) {
    return null
  }

  return (
    <div className="update-banner" role="status" data-testid="update-banner">
      <div className="update-banner-inner">
        {update.state === 'available' && update.canInstall && (
          <>
            <span className="update-banner-text">
              发现新版本 <strong className="tabular-nums">v{update.version}</strong>
            </span>
            <div className="update-banner-actions">
              {busy && <span className="update-busy-hint">运行中不能更新</span>}
              <button
                type="button"
                className="btn btn-accent-sm"
                disabled={busy}
                onClick={onInstallUpdate}
              >
                立即更新
              </button>
            </div>
          </>
        )}

        {update.state === 'available' && !update.canInstall && (
          <span className="update-banner-text">
            发现新版本 <strong className="tabular-nums">v{update.version}</strong> · 源码运行请手动更新
          </span>
        )}

        {update.state === 'downloading' && (
          <span className="update-banner-text has-icon">
            <SpinnerIcon size={15} />
            <span>正在下载并校验…</span>
          </span>
        )}

        {update.state === 'installing' && (
          <span className="update-banner-text has-icon">
            <SpinnerIcon size={15} />
            <span>即将关闭并安装，完成后自动重启</span>
          </span>
        )}
      </div>
    </div>
  )
}
