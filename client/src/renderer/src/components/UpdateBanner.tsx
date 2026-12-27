import type { ReactElement } from 'react'
import type { UpdateEvent } from '@shared/protocol'
import { strings } from '@renderer/language'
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
              {strings.newVersion} <strong className="tabular-nums">v{update.version}</strong>
            </span>
            <div className="update-banner-actions">
              {busy && <span className="update-busy-hint">{strings.noUpdateWhileRunning}</span>}
              <button
                type="button"
                className="btn btn-accent-sm"
                disabled={busy}
                onClick={onInstallUpdate}
              >
                {strings.updateNow}
              </button>
            </div>
          </>
        )}

        {update.state === 'available' && !update.canInstall && (
          <span className="update-banner-text">
            {strings.newVersion} <strong className="tabular-nums">v{update.version}</strong> · {strings.updateManually}
          </span>
        )}

        {update.state === 'downloading' && (
          <span className="update-banner-text has-icon">
            <SpinnerIcon size={15} />
            <span>{strings.downloadingAndVerifying}</span>
          </span>
        )}

        {update.state === 'installing' && (
          <span className="update-banner-text has-icon">
            <SpinnerIcon size={15} />
            <span>{strings.aboutToInstall}</span>
          </span>
        )}
      </div>
    </div>
  )
}
