"""极简纯白浅色主题（Swiss Light Minimal）定义与样式表。"""

from __future__ import annotations

from textual.theme import Theme

ARCADE_LIGHT_THEME = Theme(
    name="arcade-light",
    primary="#18181B",
    secondary="#52525B",
    accent="#2563EB",
    foreground="#18181B",
    background="#FFFFFF",
    surface="#F4F4F5",
    panel="#FAFAFA",
    success="#16A34A",
    warning="#D97706",
    error="#DC2626",
    dark=False,
)

STATE_COLORS: dict[str, str] = {
    "就绪": "#71717A",
    "待命": "#D97706",
    "运行中": "#16A34A",
    "已完成": "#16A34A",
    "已停止": "#71717A",
    "异常": "#DC2626",
}

APP_CSS = """
Screen {
    background: #FFFFFF;
    color: #18181B;
    layout: vertical;
}

#topbar {
    height: 3;
    padding: 1 3 0 3;
    background: #FFFFFF;
    border-bottom: solid #E4E4E7;
    layout: horizontal;
    align-vertical: middle;
}

#brand {
    width: 1fr;
    color: #18181B;
    text-style: bold;
    background: #FFFFFF;
}

#meta-badge {
    width: auto;
    color: #71717A;
    background: #FFFFFF;
}

#body {
    height: 1fr;
    layout: horizontal;
    background: #FFFFFF;
}

#sidebar {
    width: 22;
    height: 1fr;
    padding: 1 2;
    background: #FFFFFF;
    border-right: solid #E4E4E7;
    layout: vertical;
}

.section-label {
    color: #71717A;
    margin-bottom: 1;
    background: #FFFFFF;
}

ListView#game-list,
ListView#game-list:focus {
    height: 1fr;
    background: #FFFFFF;
    background-tint: transparent;
    border: none;
    padding: 0;
    scrollbar-size: 0 0;
}

ListView#game-list > ListItem,
ListView#game-list:focus > ListItem {
    background: #FFFFFF;
    background-tint: transparent;
    color: #52525B;
    padding: 0 1;
    height: 1;
    margin-bottom: 1;
}

ListView#game-list > ListItem.-highlight,
ListView#game-list:focus > ListItem.-highlight {
    background: #F4F4F5;
    background-tint: transparent;
    color: #18181B;
    text-style: bold;
}

#sidebar-count {
    height: 1;
    color: #A1A1AA;
    background: #FFFFFF;
}

#workspace {
    width: 1fr;
    height: 1fr;
    padding: 1 3;
    background: #FFFFFF;
    layout: vertical;
}

#game-title {
    color: #18181B;
    text-style: bold;
    background: #FFFFFF;
    height: 1;
}

#game-subtitle {
    color: #71717A;
    background: #FFFFFF;
    height: 1;
    margin-bottom: 0;
}

Rule.hairline {
    height: 1;
    margin: 0 0 1 0;
    color: #E4E4E7;
    background: #FFFFFF;
}

.kv-row {
    height: 1;
    layout: horizontal;
    background: #FFFFFF;
    margin-bottom: 0;
}

.kv-key {
    width: 11;
    color: #71717A;
    background: #FFFFFF;
}

.kv-val {
    width: 1fr;
    color: #18181B;
    background: #FFFFFF;
}

#rounds-row {
    height: 1;
    layout: horizontal;
    background: #FFFFFF;
    margin-bottom: 0;
}

.mini-btn {
    min-width: 3;
    width: 3;
    height: 1;
    border: none;
    background: #F4F4F5;
    color: #18181B;
    padding: 0;
    margin: 0 1 0 0;
}

.mini-btn:hover, .mini-btn:focus {
    background: #E4E4E7;
    color: #18181B;
    text-style: bold;
}

#rounds-value {
    width: auto;
    color: #18181B;
    text-style: bold;
    background: #FFFFFF;
    padding: 0 1 0 0;
}

#rounds-hint {
    width: 1fr;
    color: #A1A1AA;
    background: #FFFFFF;
}

#actions {
    height: 1;
    layout: horizontal;
    margin: 1 0 1 0;
    background: #FFFFFF;
}

#btn-toggle {
    width: auto;
    min-width: 12;
    height: 1;
    border: none;
    background: #18181B;
    color: #FFFFFF;
    text-style: bold;
    padding: 0 2;
    margin-right: 2;
}

#btn-toggle:hover, #btn-toggle:focus {
    background: #27272A;
    color: #FFFFFF;
}

#btn-toggle.active-run {
    background: #DC2626;
    color: #FFFFFF;
}

#btn-toggle.active-run:hover, #btn-toggle.active-run:focus {
    background: #B91C1C;
    color: #FFFFFF;
}

#btn-refresh {
    width: auto;
    min-width: 12;
    height: 1;
    border: none;
    background: #F4F4F5;
    color: #18181B;
    padding: 0 2;
}

#btn-refresh:hover, #btn-refresh:focus {
    background: #E4E4E7;
    color: #18181B;
}

#log-header {
    height: 1;
    color: #71717A;
    background: #FFFFFF;
    margin-top: 1;
}

#log-view {
    height: 1fr;
    background: #FFFFFF;
    background-tint: transparent;
    color: #18181B;
    border: none;
    padding: 0;
    overflow-x: hidden;
    overflow-y: auto;
    scrollbar-background: #FFFFFF;
    scrollbar-color: #D4D4D8;
    scrollbar-color-hover: #A1A1AA;
    scrollbar-color-active: #71717A;
    scrollbar-size-vertical: 1;
}

#footer-bar {
    height: 2;
    padding: 0 3;
    background: #FFFFFF;
    color: #71717A;
    border-top: solid #E4E4E7;
    content-align: left middle;
}
"""
