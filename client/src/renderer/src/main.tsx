import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './styles/app.css'
import { App } from './App'
import { language, strings } from './language'
import { HTML_LANG } from '@shared/strings'

const root = document.getElementById('root')
if (!root) {
  throw new Error('缺少根节点 #root')
}

document.documentElement.lang = HTML_LANG[language]
document.title = strings.appName

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>
)
