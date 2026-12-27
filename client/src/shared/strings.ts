export const LANGUAGES = ['zh', 'en', 'ja', 'ko'] as const
export type Language = (typeof LANGUAGES)[number]

/** Each language in the selector is written in its own script. */
export const LANGUAGE_NAMES: Record<Language, string> = {
  zh: '简体中文',
  en: 'English',
  ja: '日本語',
  ko: '한국어'
}

export const HTML_LANG: Record<Language, string> = {
  zh: 'zh-CN',
  en: 'en',
  ja: 'ja',
  ko: 'ko'
}

/** On first launch, follow the system language, or use English if there is no translation for it. */
export function languageForLocale(locale: string): Language {
  const primary = locale.split('-')[0]
  return LANGUAGES.find((language) => language === primary) ?? 'en'
}

const zh = {
  appName: '绝区零电玩店',
  language: '界面语言',
  close: '关闭',
  cancel: '取消',
  openLogDir: '打开日志目录',

  quitWhileRunning: '自动化正在运行，关闭会立即停止。',
  quitAnyway: '继续关闭',
  logDirNotReady: '日志目录尚未就绪',
  openLogDirFailed: (reason: string) => `无法打开日志目录：${reason}`,
  backendStartFailed: (reason: string) => `启动后台进程失败：${reason}`,
  backendUnavailable: '后台进程不可用，无法发送命令',

  selectGame: '选择游戏',
  checkingUpdate: '检查更新中',
  recheckUpdate: '点击重新检查更新',
  upToDate: '已是最新',
  hasUpdate: '有新版本',
  downloading: '下载中',
  preparingInstall: '准备安装',
  retry: '重试',

  newVersion: '发现新版本',
  noUpdateWhileRunning: '运行中不能更新',
  updateNow: '立即更新',
  updateManually: '源码运行请手动更新',
  downloadingAndVerifying: '正在下载并校验…',
  aboutToInstall: '即将关闭并安装，完成后自动重启',

  readiness: '准备情况',
  checking: '检查中…',
  checks: {
    admin: { label: '管理员权限', solution: '右键以管理员身份运行' },
    ocr: { label: 'OCR 模型', solution: '请打开日志目录查看失败原因' },
    window: { label: '游戏窗口', solution: '打开《绝区零》放到主屏，16:9 且 ≥1280×720' }
  },
  missingCount: (count: number) => `还差 ${count} 项准备`,
  finishFirst: (names: readonly string[]) => `请先完成以上准备（${names.join('、')}）`,

  connecting: '正在连接后台…',
  armed: '已待命',
  armedHeading: '切到游戏，按 F9 开始',
  armedHint: 'F10 或切走游戏窗口会立即停止',
  armedOcrLoading: 'OCR 模型正在加载，就绪后即可响应 F9',
  running: '运行中',
  initializingProgress: '正在初始化进度…',
  stop: '停止（F10）',
  done: '已完成',
  failed: '运行出错',
  stopped: '已停止',
  lastProgress: '上次进度',
  ready: '准备就绪',
  roundLimit: '局数上限',
  fewerRounds: '减少局数',
  moreRounds: '增加局数',
  roundRange: (min: number, max: number) => `范围 ${min}–${max}`,
  roundsDescription: (rounds: number) => `最多 ${rounds} 局，全部成就完成会提前结束`,
  start: '开始',
  startHint: '点开始后切到游戏按 F9',
  supportedPages: '支持起始页面：',
  readyOcrLoading: 'OCR 模型正在后台加载，开始后会自动等待加载完成',

  crashTitle: '后台进程意外退出',
  exitCode: (code: number | null, signal: string | null) =>
    `退出码：${code ?? '未知'}${signal ? `（信号 ${signal}）` : ''}`,
  errorOutput: '错误输出',
  copied: '已复制',
  copyOutput: '复制输出',
  noErrorOutput: '（无错误输出）',
  relaunch: '重新启动',

  logs: '运行记录',
  logCount: (count: number) => `${count} 条`,
  noLogPreview: '暂无记录',
  noLogs: '暂无运行记录'
}

export type Strings = typeof zh

const en: Strings = {
  appName: 'ZZZ Arcade',
  language: 'Interface language',
  close: 'Close',
  cancel: 'Cancel',
  openLogDir: 'Open log folder',

  quitWhileRunning: 'Automation is running. Closing the app stops it immediately.',
  quitAnyway: 'Close anyway',
  logDirNotReady: 'The log folder is not ready yet',
  openLogDirFailed: (reason) => `Could not open the log folder: ${reason}`,
  backendStartFailed: (reason) => `Could not start the backend: ${reason}`,
  backendUnavailable: 'The backend is not available, so the command was not sent',

  selectGame: 'Select a game',
  checkingUpdate: 'Checking for updates',
  recheckUpdate: 'Click to check for updates again',
  upToDate: 'Up to date',
  hasUpdate: 'Update available',
  downloading: 'Downloading',
  preparingInstall: 'Preparing to install',
  retry: 'Retry',

  newVersion: 'New version',
  noUpdateWhileRunning: 'Cannot update while running',
  updateNow: 'Update now',
  updateManually: 'running from source, please update manually',
  downloadingAndVerifying: 'Downloading and verifying…',
  aboutToInstall: 'The app will close to install, then restart by itself',

  readiness: 'Readiness',
  checking: 'Checking…',
  checks: {
    admin: { label: 'Administrator rights', solution: 'Right-click and choose Run as administrator' },
    ocr: { label: 'OCR model', solution: 'Open the log folder to see what went wrong' },
    window: {
      label: 'Game window',
      solution: 'Open Zenless Zone Zero on the main display at 16:9, at least 1280×720'
    }
  },
  missingCount: (count) => (count === 1 ? '1 thing left to set up' : `${count} things left to set up`),
  finishFirst: (names) => `Finish the steps above first (${names.join(', ')})`,

  connecting: 'Connecting to the backend…',
  armed: 'Standing by',
  armedHeading: 'Switch to the game and press F9',
  armedHint: 'F10 or leaving the game window stops it immediately',
  armedOcrLoading: 'The OCR model is loading. F9 works once it is ready',
  running: 'Running',
  initializingProgress: 'Preparing progress…',
  stop: 'Stop (F10)',
  done: 'Finished',
  failed: 'Something went wrong',
  stopped: 'Stopped',
  lastProgress: 'Last progress',
  ready: 'Ready',
  roundLimit: 'Round limit',
  fewerRounds: 'Fewer rounds',
  moreRounds: 'More rounds',
  roundRange: (min, max) => `Range ${min}–${max}`,
  roundsDescription: (rounds) =>
    `Up to ${rounds} ${rounds === 1 ? 'round' : 'rounds'}, ending early once every achievement is done`,
  start: 'Start',
  startHint: 'After clicking Start, switch to the game and press F9',
  supportedPages: 'Start from: ',
  readyOcrLoading: 'The OCR model is loading. You can start now; it waits until loading finishes',

  crashTitle: 'The backend stopped unexpectedly',
  exitCode: (code, signal) => `Exit code: ${code ?? 'unknown'}${signal ? ` (signal ${signal})` : ''}`,
  errorOutput: 'Error output',
  copied: 'Copied',
  copyOutput: 'Copy output',
  noErrorOutput: '(no error output)',
  relaunch: 'Restart',

  logs: 'Activity log',
  logCount: (count) => (count === 1 ? '1 entry' : `${count} entries`),
  noLogPreview: 'No entries',
  noLogs: 'No entries yet'
}

const ja: Strings = {
  appName: 'ZZZ Arcade',
  language: '表示言語',
  close: '閉じる',
  cancel: 'キャンセル',
  openLogDir: 'ログフォルダーを開く',

  quitWhileRunning: '自動プレイの実行中です。閉じるとすぐに停止します。',
  quitAnyway: '閉じる',
  logDirNotReady: 'ログフォルダーの準備ができていません',
  openLogDirFailed: (reason) => `ログフォルダーを開けませんでした：${reason}`,
  backendStartFailed: (reason) => `バックエンドを起動できませんでした：${reason}`,
  backendUnavailable: 'バックエンドを利用できないため、コマンドを送信できません',

  selectGame: 'ゲームを選択',
  checkingUpdate: '更新を確認中',
  recheckUpdate: 'クリックして更新を再確認',
  upToDate: '最新です',
  hasUpdate: '更新あり',
  downloading: 'ダウンロード中',
  preparingInstall: 'インストール準備中',
  retry: '再試行',

  newVersion: '新しいバージョン',
  noUpdateWhileRunning: '実行中は更新できません',
  updateNow: '今すぐ更新',
  updateManually: 'ソースから実行中のため、手動で更新してください',
  downloadingAndVerifying: 'ダウンロードして検証しています…',
  aboutToInstall: 'アプリを閉じてインストールします。完了後に自動で再起動します',

  readiness: '準備状況',
  checking: '確認中…',
  checks: {
    admin: { label: '管理者権限', solution: '右クリックして「管理者として実行」してください' },
    ocr: { label: 'OCR モデル', solution: 'ログフォルダーを開いて原因を確認してください' },
    window: {
      label: 'ゲームウィンドウ',
      solution: '『ゼンレスゾーンゼロ』をメイン画面に表示（16:9、1280×720 以上）'
    }
  },
  missingCount: (count) => `準備があと ${count} 件あります`,
  finishFirst: (names) => `先に上の準備を完了してください（${names.join('、')}）`,

  connecting: 'バックエンドに接続しています…',
  armed: '待機中',
  armedHeading: 'ゲームに切り替えて F9 で開始',
  armedHint: 'F10 を押すか、ゲーム画面から離れるとすぐに停止します',
  armedOcrLoading: 'OCR モデルを読み込み中です。準備ができると F9 が使えます',
  running: '実行中',
  initializingProgress: '進捗を準備しています…',
  stop: '停止（F10）',
  done: '完了',
  failed: 'エラーが発生しました',
  stopped: '停止しました',
  lastProgress: '前回の進捗',
  ready: '準備完了',
  roundLimit: 'ラウンド上限',
  fewerRounds: 'ラウンド数を減らす',
  moreRounds: 'ラウンド数を増やす',
  roundRange: (min, max) => `範囲 ${min}～${max}`,
  roundsDescription: (rounds) => `最大 ${rounds} ラウンド。全アチーブメント達成で早めに終了します`,
  start: '開始',
  startHint: '開始を押したら、ゲームに切り替えて F9',
  supportedPages: '開始できる画面：',
  readyOcrLoading: 'OCR モデルを読み込み中です。開始後、読み込みが終わるまで自動で待ちます',

  crashTitle: 'バックエンドが予期せず終了しました',
  exitCode: (code, signal) => `終了コード：${code ?? '不明'}${signal ? `（シグナル ${signal}）` : ''}`,
  errorOutput: 'エラー出力',
  copied: 'コピーしました',
  copyOutput: '出力をコピー',
  noErrorOutput: '（エラー出力なし）',
  relaunch: '再起動',

  logs: '実行ログ',
  logCount: (count) => `${count} 件`,
  noLogPreview: '記録なし',
  noLogs: '実行ログはまだありません'
}

const ko: Strings = {
  appName: 'ZZZ Arcade',
  language: '화면 언어',
  close: '닫기',
  cancel: '취소',
  openLogDir: '로그 폴더 열기',

  quitWhileRunning: '자동 플레이가 실행 중입니다. 닫으면 바로 중지됩니다.',
  quitAnyway: '닫기',
  logDirNotReady: '로그 폴더가 아직 준비되지 않았습니다',
  openLogDirFailed: (reason) => `로그 폴더를 열지 못했습니다: ${reason}`,
  backendStartFailed: (reason) => `백엔드를 시작하지 못했습니다: ${reason}`,
  backendUnavailable: '백엔드를 사용할 수 없어 명령을 보내지 못했습니다',

  selectGame: '게임 선택',
  checkingUpdate: '업데이트 확인 중',
  recheckUpdate: '눌러서 업데이트 다시 확인',
  upToDate: '최신 버전',
  hasUpdate: '새 버전 있음',
  downloading: '다운로드 중',
  preparingInstall: '설치 준비 중',
  retry: '다시 시도',

  newVersion: '새 버전',
  noUpdateWhileRunning: '실행 중에는 업데이트할 수 없습니다',
  updateNow: '지금 업데이트',
  updateManually: '소스에서 실행 중이므로 직접 업데이트하세요',
  downloadingAndVerifying: '다운로드 및 검증 중…',
  aboutToInstall: '앱을 닫고 설치합니다. 끝나면 자동으로 다시 시작합니다',

  readiness: '준비 상태',
  checking: '확인 중…',
  checks: {
    admin: { label: '관리자 권한', solution: '마우스 오른쪽 버튼을 눌러 관리자 권한으로 실행하세요' },
    ocr: { label: 'OCR 모델', solution: '로그 폴더를 열어 원인을 확인하세요' },
    window: {
      label: '게임 창',
      solution: '「젠레스 존 제로」를 주 모니터에 16:9, 1280×720 이상으로 띄우세요'
    }
  },
  missingCount: (count) => `준비할 항목이 ${count}개 남았습니다`,
  finishFirst: (names) => `먼저 위 준비를 마치세요 (${names.join(', ')})`,

  connecting: '백엔드에 연결하는 중…',
  armed: '대기 중',
  armedHeading: '게임으로 전환해 F9로 시작',
  armedHint: 'F10을 누르거나 게임 창을 벗어나면 바로 중지합니다',
  armedOcrLoading: 'OCR 모델을 불러오는 중입니다. 준비되면 F9를 쓸 수 있습니다',
  running: '실행 중',
  initializingProgress: '진행도를 준비하는 중…',
  stop: '중지 (F10)',
  done: '완료',
  failed: '오류 발생',
  stopped: '중지됨',
  lastProgress: '지난 진행도',
  ready: '준비 완료',
  roundLimit: '라운드 한도',
  fewerRounds: '라운드 줄이기',
  moreRounds: '라운드 늘리기',
  roundRange: (min, max) => `범위 ${min}~${max}`,
  roundsDescription: (rounds) => `최대 ${rounds}라운드, 모든 업적을 달성하면 일찍 끝납니다`,
  start: '시작',
  startHint: '시작을 누른 뒤 게임으로 전환해 F9를 누르세요',
  supportedPages: '시작할 수 있는 화면: ',
  readyOcrLoading: 'OCR 모델을 불러오는 중입니다. 시작하면 다 불러올 때까지 자동으로 기다립니다',

  crashTitle: '백엔드가 예기치 않게 종료되었습니다',
  exitCode: (code, signal) => `종료 코드: ${code ?? '알 수 없음'}${signal ? ` (신호 ${signal})` : ''}`,
  errorOutput: '오류 출력',
  copied: '복사됨',
  copyOutput: '출력 복사',
  noErrorOutput: '(오류 출력 없음)',
  relaunch: '다시 시작',

  logs: '실행 기록',
  logCount: (count) => `${count}개`,
  noLogPreview: '기록 없음',
  noLogs: '아직 실행 기록이 없습니다'
}

export const STRINGS: Record<Language, Strings> = { zh, en, ja, ko }
