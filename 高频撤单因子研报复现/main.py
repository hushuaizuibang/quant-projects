#!/usr/bin/env python3
"""主程序：按步骤调用各脚本。

  python main.py life   20261215 20261215          # 第 1 步：生命周期表 + 数据校验（单日）
  python main.py feat   20260105 20261216 --workers 8   # 第 2 步：日度撤单特征（可中断续跑）
  python main.py factor 20260101 20261216          # 第 3 步：构建因子 + RankIC 检验
  python main.py bt     20                         # 第 4 步：分组回测 + 合成 + 净值（参数 = 调仓周期）
  python main.py report path/to/backtest.log       # 由回测日志里的 NAV 表画净值图
  python main.py demo   /tmp/cancel_demo           # 合成数据上跑通第 3、4 步和画图

真实数据路径见 config.py（环境变量 L2_SRC / CANCEL_WORK / XQ_DATA）。
"""
import subprocess
import sys
from pathlib import Path

import config


def run(step, args, **env_over):
    cmd = [sys.executable, '-u', str(config.SCRIPTS[step]), *args]
    print('>>', ' '.join(cmd), flush=True)
    return subprocess.run(cmd, env=config.env(**env_over), check=True)


def demo(root):
    sys.path.insert(0, str(config.ROOT / 'data'))
    import synthetic
    work, xq = synthetic.make(root)
    run('factor', [], CANCEL_WORK=work, XQ_DATA=xq)
    log = Path(work) / 'backtest_demo.log'
    with open(log, 'w') as fh:
        subprocess.run([sys.executable, '-u', str(config.SCRIPTS['bt']), '20'],
                       env=config.env(CANCEL_WORK=work, XQ_DATA=xq), check=True, stdout=fh, stderr=subprocess.STDOUT)
    print(f'回测日志：{log}')
    import reporting
    png = reporting.plot_q1_excess(reporting.read_nav(log), Path(work) / 'demo_q1_excess.png',
                                   title='合成数据（仅用于跑通流程，不代表真实市场）')
    print(f'净值图：{png}')


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'):
        print(__doc__)
        sys.exit(0)
    step, rest = sys.argv[1], sys.argv[2:]
    if step == 'demo':
        demo(rest[0] if rest else '/tmp/cancel_demo')
    elif step == 'report':
        import reporting
        nav = reporting.read_nav(rest[0])
        out = Path(rest[1]) if len(rest) > 1 else Path(rest[0]).with_suffix('.png')
        print(reporting.plot_q1_excess(nav, out))
    elif step in config.SCRIPTS:
        run(step, rest)
    else:
        sys.exit(f'未知步骤 {step}；可选 life / feat / factor / bt / report / demo')
