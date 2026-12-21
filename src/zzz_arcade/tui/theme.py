"""极简纯白浅色主题：调色板、Textual 主题与样式表。"""

from __future__ import annotations

from textual.theme import Theme

# 调色板（Zinc 灰阶 + 语义色），样式表与代码内渲染的富文本共用这一份
INK = "#18181B"
INK_SOFT = "#3F3F46"
MUTED = "#71717A"
FAINT = "#A1A1AA"
HAIRLINE = "#E4E4E7"
SURFACE = "#F4F4F5"
WHITE = "#FFFFFF"
SUCCESS = "#16A34A"
WARNING = "#D97706"
ERROR = "#DC2626"
ACCENT = "#2563EB"

ARCADE_LIGHT_THEME = Theme(
    name="arcade-light",
    primary=INK,
    secondary=INK_SOFT,
    accent=ACCENT,
    foreground=INK,
    background=WHITE,
    surface=SURFACE,
    panel="#FAFAFA",
    success=SUCCESS,
    warning=WARNING,
    error=ERROR,
    dark=False,
    variables={
        "ink-soft": INK_SOFT,
        "ink-muted": MUTED,
        "ink-faint": FAINT,
        "hairline": HAIRLINE,
        "block-hover-background": SURFACE,
    },
)

APP_CSS = """
Screen {
    background: $background;
    color: $foreground;
}

/* ── 顶栏 ───────────────────────────── */

#header {
    dock: top;
    height: 2;
    padding: 0 2;
    border-bottom: solid $hairline;
}

#brand {
    width: 1fr;
    text-style: bold;
}

#version {
    width: auto;
    color: $ink-faint;
}

/* ── 底栏按键提示 ───────────────────── */

#keybar {
    dock: bottom;
    height: 1;
    padding: 0 2;
    background: $surface;
    color: $ink-muted;
}

/* ── 左侧项目列表 ───────────────────── */

#sidebar {
    width: 20;
    padding: 1 1 1 2;
    border-right: solid $hairline;
}

Screen.-narrow #sidebar {
    width: 16;
    padding: 0 1 1 2;
}

.section-label {
    height: 1;
    margin-bottom: 1;
    color: $ink-muted;
}

#game-list,
#game-list:focus {
    height: 1fr;
    background: $background;
    background-tint: transparent;
    scrollbar-size: 0 0;
}

#game-list > ListItem,
#game-list:focus > ListItem {
    height: 1;
    padding: 0 1;
    background: $background;
    color: $ink-muted;
    text-style: none;
}

#game-list > ListItem.-highlight {
    background: $surface;
    color: $foreground;
    text-style: bold;
}

#game-list:focus > ListItem.-highlight {
    background: $primary;
    color: $background;
    text-style: bold;
}

#game-list:disabled > ListItem.-highlight {
    background: $surface;
    color: $foreground;
}

#sidebar-count {
    dock: bottom;
    height: 1;
    color: $ink-faint;
}

/* ── 主工作区 ───────────────────────── */

#main {
    width: 1fr;
    padding: 1 2 0 2;
}

Screen.-narrow #main {
    padding: 0 2;
}

#title-row {
    height: auto;
}

#game-title {
    width: auto;
    text-style: bold;
}

#summary {
    width: 1fr;
    padding: 0 2;
    text-align: right;
    color: $ink-muted;
}

#state-pill {
    width: auto;
    padding: 0 1;
    text-style: bold;
}

#state-pill.-idle    { background: $surface; color: $ink-soft; }
#state-pill.-armed   { background: #FEF3C7;  color: #B45309; }
#state-pill.-running { background: #DCFCE7;  color: #15803D; }
#state-pill.-done    { background: #DBEAFE;  color: #1D4ED8; }
#state-pill.-stopped { background: $surface; color: $ink-soft; }
#state-pill.-error   { background: #FEE2E2;  color: #B91C1C; }

#game-subtitle {
    height: 1;
    margin-bottom: 1;
    color: $ink-muted;
}

/* 卡片：宽屏左右并排，窄屏上下堆叠 */

#cards {
    height: auto;
}

Screen.-narrow #cards {
    layout: vertical;
}

.card {
    height: auto;
    min-height: 6;
    padding: 0 1;
    border: round $hairline;
    border-title-color: $ink-muted;
}

#check-card {
    width: 5fr;
    margin-right: 1;
}

/* 与左侧卡片等高：父容器按左侧内容定高，右侧取满 */
#run-card {
    width: 3fr;
    height: 100%;
}

Screen.-narrow .card {
    width: 1fr;
    min-height: 0;
    margin-right: 0;
}

Screen.-narrow #run-card {
    height: auto;
}

.row {
    height: auto;
}

.mark {
    width: 2;
}

.key {
    width: 10;
    color: $ink-muted;
}

#check-card .key {
    width: 12;
}

.val {
    width: 1fr;
}

#progress-box {
    height: auto;
}

#progress-empty {
    color: $ink-faint;
}

#rounds-row {
    height: 1;
}

#rounds-value {
    width: auto;
    padding: 0 1;
    text-style: bold;
}

#rounds-range {
    width: 1fr;
    padding-left: 1;
    color: $ink-faint;
}

/* ── 按钮 ───────────────────────────── */

Button.flat {
    height: 1;
    min-width: 3;
    border: none;
    padding: 0;
    background: $surface;
    color: $foreground;
    text-style: none;
}

Button.flat:hover {
    background: $hairline;
}

Button.flat:disabled {
    color: $ink-faint;
    background: $surface;
}

.mini {
    width: 3;
}

#btn-toggle {
    width: auto;
    min-width: 14;
    padding: 0 2;
    background: $primary;
    color: $background;
    text-style: bold;
}

#btn-toggle:hover {
    background: $ink-soft;
}

#btn-toggle.-stop {
    background: $error;
}

#btn-toggle.-stop:hover {
    background: #B91C1C;
}

/* ── 操作引导与运行记录 ─────────────── */

#actions {
    height: 1;
    margin: 1 0;
}

#steps {
    width: 1fr;
    padding-left: 2;
}

#log-view {
    height: 1fr;
    min-height: 4;
    padding: 0 1;
    background: $background;
    background-tint: transparent;
    border: round $hairline;
    border-title-color: $ink-muted;
    scrollbar-size-vertical: 1;
    scrollbar-background: $background;
    scrollbar-color: $hairline;
    scrollbar-color-hover: $ink-faint;
    scrollbar-color-active: $ink-muted;
}

#log-view:focus {
    background-tint: transparent;
    border: round $ink-faint;
}
"""
