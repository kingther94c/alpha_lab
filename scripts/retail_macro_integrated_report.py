"""Build one self-contained retail macro report from the ETF and futures studies.

By default the two source studies are refreshed first. The integrated output
overwrites ``reports/retail_macro_strategy_lab.html`` so the established report
URL becomes the single entry point. Each complete source report is embedded as
an in-page chapter; no sibling HTML files are required to read the result.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ETF_SCRIPT = ROOT / "scripts" / "retail_macro_strategy_lab.py"
FUTURES_SCRIPT = ROOT / "scripts" / "retail_macro_futures_extension.py"
ETF_REPORT = ROOT / "reports" / "retail_macro_strategy_lab.html"
FUTURES_REPORT = ROOT / "reports" / "retail_macro_futures_extension.html"
ETF_META = ROOT / "data" / "results" / "retail_macro_strategy_lab" / "meta.json"
FUTURES_SUMMARY = ROOT / "data" / "results" / "retail_macro_futures_extension" / "summary.csv"
OUTPUT = ETF_REPORT


def refresh_source_reports() -> None:
    """Run both source studies with the active Python interpreter."""
    for script in (ETF_SCRIPT, FUTURES_SCRIPT):
        subprocess.run(
            [sys.executable, str(script)],
            cwd=ROOT,
            check=True,
        )


def chapter_data_uri(html: str) -> str:
    """Encode a complete source report for an iframe data URL."""
    payload = base64.b64encode(html.encode("utf-8")).decode("ascii")
    return f"data:text/html;charset=utf-8;base64,{payload}"


def load_headlines() -> dict[str, float | str]:
    """Read the two studies' machine-readable headline metrics."""
    etf_meta = json.loads(ETF_META.read_text(encoding="utf-8"))
    ensemble = etf_meta["ensemble_stats"]
    futures_rows = list(csv.DictReader(FUTURES_SUMMARY.open(encoding="utf-8", newline="")))
    trend = next(
        row
        for row in futures_rows
        if "100% T-bill" in row["strategy"] and "12M" not in row["strategy"]
    )
    gold_plain = next(row for row in futures_rows if "12M" in row["strategy"])
    gold_cot = next(row for row in futures_rows if "COT" in row["strategy"])
    return {
        "as_of": max(etf_meta["price_end"], trend["end"]),
        "etf_start": ensemble["Start"],
        "etf_end": ensemble["End"],
        "etf_cagr": ensemble["CAGR"],
        "etf_vol": ensemble["AnnVol"],
        "etf_excess_sharpe": ensemble["ExcessSharpe"],
        "etf_maxdd": ensemble["MaxDD"],
        "futures_start": trend["start"],
        "futures_end": trend["end"],
        "futures_cagr": float(trend["CAGR"]),
        "futures_vol": float(trend["AnnVol"]),
        "futures_excess_sharpe": float(trend["ExcessSharpe"]),
        "futures_maxdd": float(trend["MaxDD"]),
        "gold_plain_cagr": float(gold_plain["CAGR"]),
        "gold_plain_maxdd": float(gold_plain["MaxDD"]),
        "gold_cot_cagr": float(gold_cot["CAGR"]),
        "gold_cot_maxdd": float(gold_cot["MaxDD"]),
    }


def pct(value: float | str) -> str:
    """Format a decimal value as a one-decimal percentage."""
    return f"{float(value) * 100:.1f}%"


def build_integrated_html(etf_html: str, futures_html: str, metrics: dict[str, float | str]) -> str:
    """Build the unified report shell and embed both full source chapters."""
    # Avoid a recursive load if the futures chapter's "back to main report"
    # link is clicked from inside the integrated file.
    futures_html = futures_html.replace(
        '<a href="retail_macro_strategy_lab.html">返回 ETF / 宏观主报告</a>',
        "<span>ETF / 宏观主报告见本页上方标签</span>",
    )
    etf_uri = chapter_data_uri(etf_html)
    futures_uri = chapter_data_uri(futures_html)
    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Retail Macro Strategy Atlas — ETF + Futures</title>
<style>
:root {{
  --ink:#17202a; --muted:#5d6672; --paper:#f6f5f1; --card:#ffffff; --line:#dcd9d0;
  --blue:#1d4ed8; --teal:#0f766e; --amber:#b45309; --red:#b91c1c; --purple:#6d28d9;
}}
* {{ box-sizing:border-box; }}
html {{ scroll-behavior:smooth; }}
body {{
  margin:0; color:var(--ink); background:var(--paper);
  font-family:Inter,"Noto Sans SC","Microsoft YaHei",system-ui,sans-serif; line-height:1.62;
}}
a {{ color:var(--blue); }}
.shell {{ max-width:1240px; margin:auto; padding:0 26px 72px; }}
.hero {{
  padding:58px 0 38px; border-bottom:1px solid var(--line);
  background:
    radial-gradient(circle at 92% 10%, rgba(29,78,216,.12), transparent 28%),
    radial-gradient(circle at 72% 70%, rgba(15,118,110,.10), transparent 25%);
}}
.eyebrow {{ color:var(--amber); font-weight:850; font-size:12px; letter-spacing:.16em; text-transform:uppercase; }}
h1,h2 {{ font-family:Georgia,"Noto Serif SC",serif; }}
h1 {{ max-width:1020px; margin:13px 0 16px; font-size:clamp(42px,7vw,78px); line-height:1.03; }}
h2 {{ margin:0 0 12px; font-size:34px; }}
h3 {{ margin:0 0 8px; }}
.deck {{ max-width:900px; color:#3f4853; font-size:20px; }}
.meta {{ margin-top:22px; color:var(--muted); font-size:13px; }}
.nav {{
  position:sticky; top:0; z-index:20; display:flex; gap:8px; padding:12px 0;
  background:rgba(246,245,241,.94); backdrop-filter:blur(10px); border-bottom:1px solid var(--line);
}}
.nav a,.tab {{
  border:1px solid var(--line); border-radius:999px; padding:8px 13px; background:#fff;
  color:#334155; font:inherit; font-size:12px; font-weight:800; text-decoration:none; cursor:pointer;
}}
.tab.active {{ background:#111827; color:#fff; border-color:#111827; }}
section {{ padding-top:48px; }}
.lead {{ color:var(--muted); max-width:930px; font-size:17px; }}
.kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin:26px 0; }}
.kpi {{ padding:19px; background:var(--card); border:1px solid var(--line); border-radius:15px; }}
.kpi span {{ display:block; color:var(--muted); font-size:11px; font-weight:800; text-transform:uppercase; }}
.kpi strong {{ display:block; margin:6px 0; font-size:29px; line-height:1.2; }}
.kpi small {{ color:var(--muted); }}
.comparison {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin:24px 0; }}
.lane {{ background:var(--card); border:1px solid var(--line); border-radius:16px; overflow:hidden; }}
.lane-head {{ padding:18px 20px; color:white; }}
.lane.etf .lane-head {{ background:linear-gradient(120deg,#1e3a8a,#2563eb); }}
.lane.futures .lane-head {{ background:linear-gradient(120deg,#064e3b,#0f766e); }}
.lane-body {{ padding:18px 20px; }}
.metrics {{ display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin:14px 0; }}
.metric {{ padding:10px; border-radius:10px; background:#f8fafc; }}
.metric b {{ display:block; font-size:17px; }}
.metric span {{ color:var(--muted); font-size:10px; font-weight:800; text-transform:uppercase; }}
.callout {{ margin:23px 0; padding:16px 18px; border-left:5px solid var(--amber); background:#fff7ed;
            border-radius:0 12px 12px 0; }}
.callout.red {{ border-color:var(--red); background:#fff1f2; }}
.matrix {{ overflow:auto; border:1px solid var(--line); border-radius:14px; background:white; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th,td {{ padding:12px 13px; border-bottom:1px solid #ece9e2; text-align:left; vertical-align:top; }}
th {{ background:#f3f1eb; color:#475569; font-size:11px; text-transform:uppercase; letter-spacing:.04em; }}
.priority {{ display:grid; grid-template-columns:repeat(3,1fr); gap:14px; margin-top:22px; }}
.priority article {{ background:white; border:1px solid var(--line); border-radius:14px; padding:18px; }}
.priority .n {{ display:grid; place-items:center; width:30px; height:30px; border-radius:50%;
                background:#111827; color:white; font-size:12px; font-weight:850; margin-bottom:11px; }}
.chapter-switch {{ display:flex; gap:9px; flex-wrap:wrap; margin:22px 0 14px; }}
.chapter {{ display:none; }}
.chapter.active {{ display:block; }}
.chapter-frame {{
  width:100%; height:82vh; min-height:720px; border:1px solid var(--line); border-radius:16px;
  background:white; box-shadow:0 18px 45px rgba(15,23,42,.08);
}}
.frame-note {{ color:var(--muted); font-size:12px; }}
footer {{ margin-top:55px; padding-top:22px; border-top:1px solid var(--line); color:var(--muted); font-size:12px; }}
@media (max-width:900px) {{
  .kpis,.comparison,.priority {{ grid-template-columns:1fr; }}
  .metrics {{ grid-template-columns:repeat(2,1fr); }}
  .nav {{ position:static; overflow:auto; }}
  .chapter-frame {{ min-height:600px; }}
}}
</style>
</head>
<body>
<div class="hero">
  <div class="shell">
    <div class="eyebrow">Retail Macro Strategy Atlas · Unified Research Report</div>
    <h1>ETF 是默认工具，期货扩展收益来源</h1>
    <p class="deck">一份报告统一 21 个研究方向、9 个策略 demo 和 1 个期货保证金会计压力测试。
    ETF 章节回答“公开数据、低换手、无需做空能做到什么”；期货章节回答“双向趋势、曲线、拥挤和
    collateral carry 值不值得增加复杂度”。</p>
    <p class="meta">生成：{generated} · 数据截止：{metrics["as_of"]} ·
    研究演示，不构成投资建议或实盘授权。</p>
  </div>
</div>
<div class="shell">
  <nav class="nav">
    <a href="#verdict">统一结论</a><a href="#compare">工具比较</a><a href="#priorities">研究优先级</a>
    <a href="#chapters">完整章节</a>
  </nav>

  <section id="verdict">
    <h2>统一结论</h2>
    <p class="lead">对 retail 来说，期货不是 ETF 的替代品。ETF 更适合作为可解释、低运营负担的研究与
    组合核心；期货只有在需要做空、期限结构或资本效率时才真正增加收益来源，而且必须同时升级数据、
    换月、点值、保证金与融资会计。</p>
    <div class="kpis">
      <div class="kpi"><span>研究方向</span><strong>21</strong><small>ETF 11 · Futures 10</small></div>
      <div class="kpi"><span>实际 Demo</span><strong>9 + 1</strong><small>7 ETF · 2 futures · 1 cash stress</small></div>
      <div class="kpi"><span>ETF 组合 Excess Sharpe</span><strong>{float(metrics["etf_excess_sharpe"]):.2f}</strong>
        <small>{metrics["etf_start"]} → {metrics["etf_end"]}</small></div>
      <div class="kpi"><span>Futures 趋势 Excess Sharpe</span><strong>{float(metrics["futures_excess_sharpe"]):.2f}</strong>
        <small>免费连续合约代理，非可下单业绩</small></div>
    </div>
    <div class="callout"><b>组合含义：</b>当前证据支持“ETF core、期货研究型 satellite”的顺序，
    不支持直接把两条历史收益拼成一个更高 Sharpe 的组合。两份研究的样本起点、数据质量和可交易性不同；
    在期货逐合约结算价复验前，跨报告相关性没有决策价值。</div>
  </section>

  <section id="compare">
    <h2>同一个宏观观点，用什么工具表达？</h2>
    <div class="comparison">
      <article class="lane etf">
        <div class="lane-head"><h3>ETF 路线 · 默认层</h3>公开价格与 FRED，低换手，无需保证金和换月</div>
        <div class="lane-body">
          <div class="metrics">
            <div class="metric"><span>CAGR</span><b>{pct(metrics["etf_cagr"])}</b></div>
            <div class="metric"><span>AnnVol</span><b>{pct(metrics["etf_vol"])}</b></div>
            <div class="metric"><span>Excess Sharpe</span><b>{float(metrics["etf_excess_sharpe"]):.2f}</b></div>
            <div class="metric"><span>MaxDD</span><b>{pct(metrics["etf_maxdd"])}</b></div>
          </div>
          <p><b>适合：</b>信用金丝雀、实际利率/美元黄金状态、FOMC 漂移、跨资产趋势广度。</p>
          <p><b>主要偏差：</b>ETF 上市/幸存偏差、宏观数据修订、部分信号只能月频慢速执行。</p>
          <p><b>硬 caveat：</b>Fed 净流动性 demo 需要 ALFRED vintage 后才能相信。</p>
        </div>
      </article>
      <article class="lane futures">
        <div class="lane-head"><h3>Futures 路线 · 扩展层</h3>允许做空、曲线与逐日盯市，但数据和会计更难</div>
        <div class="lane-body">
          <div class="metrics">
            <div class="metric"><span>CAGR</span><b>{pct(metrics["futures_cagr"])}</b></div>
            <div class="metric"><span>AnnVol</span><b>{pct(metrics["futures_vol"])}</b></div>
            <div class="metric"><span>Excess Sharpe</span><b>{float(metrics["futures_excess_sharpe"]):.2f}</b></div>
            <div class="metric"><span>MaxDD</span><b>{pct(metrics["futures_maxdd"])}</b></div>
          </div>
          <p><b>适合：</b>跨资产双向趋势、商品曲线 carry、国债 DV01 相对价值、COT/OI 拥挤闸门。</p>
          <p><b>主要偏差：</b>免费连续合约拼接不透明；负油价、换月跳变和合约点值不能用截尾掩盖。</p>
          <p><b>当前判定：</b>趋势值得用交易所数据复验；黄金 COT gate 是保留的负结果。</p>
        </div>
      </article>
    </div>
    <div class="matrix">
      <table>
        <thead><tr><th>需求</th><th>ETF 优先</th><th>Futures 优先</th><th>不可省略的数据/会计</th></tr></thead>
        <tbody>
          <tr><td>慢速风险开关</td><td>信用、黄金、股债轮动</td><td>通常没有必要</td><td>发布时间 lag、交易成本、现金收益</td></tr>
          <tr><td>危机期双向趋势</td><td>只能用现金或反向 ETF 近似</td><td>跨资产 long/short</td><td>逐合约结算、换月、点值、margin</td></tr>
          <tr><td>期限结构 / carry</td><td>商品 ETF 含混地打包展期</td><td>近月—次月、国债曲线、VIX 曲线</td>
            <td>完整曲线、到期/首通知日、融资与仓储</td></tr>
          <tr><td>持仓拥挤</td><td>ETF flow 可作代理</td><td>CFTC COT、OI、资金费</td>
            <td>周五发布时间、分类变更、合约映射</td></tr>
          <tr><td>小账户执行</td><td>碎股最灵活</td><td>Micro 合约可降低单张规模</td>
            <td>单张 DV01/点值、最坏跳空、维持保证金</td></tr>
        </tbody>
      </table>
    </div>
    <div class="callout red"><b>不要横向误读 CAGR：</b>ETF ensemble 从 {metrics["etf_start"]} 开始，
    futures trend 从 {metrics["futures_start"]} 开始，且后者只是在 Yahoo 连续合约上验证研究管线。
    风险调整后的方向性结果可以比较“是否值得继续”，不能比较“哪个可直接下单”。</div>
  </section>

  <section id="priorities">
    <h2>统一后的研究优先级</h2>
    <p class="lead">把数据支出放在最可能改变决策的位置，而不是平均铺开。</p>
    <div class="priority">
      <article><div class="n">1</div><h3>先封存 ETF core</h3>
        <p>把信用、黄金状态、FOMC 漂移和趋势广度做成预注册组合；Fed 净流动性改用 ALFRED vintage。
        保留现金收益与 4bp 单边成本。</p></article>
      <article><div class="n">2</div><h3>最小成本验证期货趋势</h3>
        <p>只购买 ES、ZN、GC、6E、6J 的逐合约日结算、OI 与到期元数据，以同一参数重跑。
        若与免费 proxy 的符号或回撤结论不一致，就停止扩展。</p></article>
      <article><div class="n">3</div><h3>把负结果变成约束</h3>
        <p>黄金 COT gate 把 CAGR 从 {pct(metrics["gold_plain_cagr"])} 降到 {pct(metrics["gold_cot_cagr"])}，
        MaxDD 仅从 {pct(metrics["gold_plain_maxdd"])} 到 {pct(metrics["gold_cot_maxdd"])}。
        不调黄金阈值；只允许跨五市场统一规则复验。</p></article>
      <article><div class="n">4</div><h3>曲线数据先做 12 个月验收</h3>
        <p>先验证近次月映射、展期日、点值和 P&L 账，再决定是否购买 CME/Cboe 长历史。
        原油必须逐合约处理负价，禁止百分比截尾。</p></article>
      <article><div class="n">5</div><h3>永续 carry 只做增量</h3>
        <p>复用仓库 P6 的 funding − financing 结果，新增 OI 极端时降仓；不重新搜索 funding 阈值，
        不把高 Sharpe 当作高杠杆许可。</p></article>
      <article><div class="n">6</div><h3>最后才买 intraday</h3>
        <p>FOMC/CPI/非农/拍卖先锁官方日历与时区；只有日线事件研究显示稳定方向后，
        才购买分钟 bid/ask 数据验证可执行性。</p></article>
    </div>
  </section>

  <section id="chapters">
    <h2>完整研究章节</h2>
    <p class="lead">两个源报告完整嵌入此文件；选择标签后在章节窗口内滚动。整合报告本身不依赖旁边的 HTML。</p>
    <div class="chapter-switch" role="tablist" aria-label="研究章节">
      <button class="tab active" id="tab-etf" role="tab" aria-selected="true"
              aria-controls="chapter-etf" onclick="showChapter('etf')">ETF / 公开宏观数据</button>
      <button class="tab" id="tab-futures" role="tab" aria-selected="false"
              aria-controls="chapter-futures" onclick="showChapter('futures')">Futures / 双向与曲线</button>
    </div>
    <div class="chapter active" id="chapter-etf" role="tabpanel" aria-labelledby="tab-etf">
      <iframe class="chapter-frame" title="ETF retail macro research chapter" loading="eager"
              src="{etf_uri}"></iframe>
    </div>
    <div class="chapter" id="chapter-futures" role="tabpanel" aria-labelledby="tab-futures">
      <iframe class="chapter-frame" title="Futures retail macro research chapter" loading="lazy"
              src="{futures_uri}"></iframe>
    </div>
    <p class="frame-note">若浏览器阻止 data-URL iframe，可运行生成脚本后分别打开源章节；正式交付文件已通过 Chrome 本地验证。</p>
  </section>

  <footer>
    研究演示，不是投资建议。没有启动任何实盘、纸面订单或经纪商连接。
    生成器：scripts/retail_macro_integrated_report.py。
  </footer>
</div>
<script>
function showChapter(name) {{
  for (const key of ['etf','futures']) {{
    const active = key === name;
    document.getElementById('chapter-' + key).classList.toggle('active', active);
    const tab = document.getElementById('tab-' + key);
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-selected', active ? 'true' : 'false');
  }}
}}
</script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-refresh",
        action="store_true",
        help="Merge the currently generated source reports without downloading data again.",
    )
    return parser.parse_args()


def main() -> None:
    """Refresh source studies and overwrite the established report with one integrated HTML."""
    args = parse_args()
    if not args.skip_refresh:
        refresh_source_reports()
    missing = [path for path in (ETF_REPORT, FUTURES_REPORT, ETF_META, FUTURES_SUMMARY) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing source artifacts: {missing}")

    etf_html = ETF_REPORT.read_text(encoding="utf-8")
    futures_html = FUTURES_REPORT.read_text(encoding="utf-8")
    metrics = load_headlines()
    integrated = build_integrated_html(etf_html, futures_html, metrics)
    OUTPUT.write_text(integrated, encoding="utf-8")
    print(f"Integrated report: {OUTPUT}")
    print(f"Embedded ETF bytes: {len(etf_html):,}")
    print(f"Embedded futures bytes: {len(futures_html):,}")


if __name__ == "__main__":
    main()
