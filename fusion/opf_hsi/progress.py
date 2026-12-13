# -*- coding: utf-8 -*-
"""
opf_hsi.progress —— 进度事件（供图形界面 HPF.exe 显示进度与预估剩余时间）。

环境变量 HPF_PROGRESS_FILE 指向一个文本文件时，每个事件追加一行 JSON：
  {"ev": "phase", "key": "02.hyp", "label": "初值多假设检验", "total": 61, "t": ...}
  {"ev": "tick", "key": "02.hyp", "done": 12, "total": 61, "t": ...}
没有设置该变量时（命令行运行）所有函数都不做任何事。
"""
from __future__ import annotations

import json
import os
import time

_PATH = os.environ.get('HPF_PROGRESS_FILE') or ''
_state = {'key': None, 'total': 0, 'done': 0}


def enabled() -> bool:
    return bool(_PATH)


def _emit(ev: dict) -> None:
    if not _PATH:
        return
    ev['t'] = time.time()
    try:
        with open(_PATH, 'a', encoding='utf-8') as f:
            f.write(json.dumps(ev, ensure_ascii=False) + '\n')
    except OSError:
        pass


def phase(key: str, label: str, total: int = 0) -> None:
    """开始一个阶段；total 为该阶段的任务数（0 = 不计数）。"""
    _state.update(key=key, total=int(total), done=0)
    _emit({'ev': 'phase', 'key': key, 'label': label, 'total': int(total)})


def tick(n: int = 1) -> None:
    if _state['key'] is None:
        return
    _state['done'] += int(n)
    _emit({'ev': 'tick', 'key': _state['key'], 'done': _state['done'], 'total': _state['total']})


def message(msg: str) -> None:
    _emit({'ev': 'msg', 'msg': str(msg)})
