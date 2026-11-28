"""routellm baselines

- https://colab.research.google.com/drive/1KKwoAR2FO9ZN_WH1ZrFr7fmYuSqWDnlU
- https://docs.screamingface.ai/sf-client/guides/connections
- https://www.lmsys.org/blog/2024-07-01-routellm/
- https://github.com/lm-sys/RouteLLM
- https://docs.screamingface.ai/sf-client/guides/benchmarks
"""
# %%
from types import SimpleNamespace; from rich import print; pp=print; import screamingface as sf;sfc=sf.Client(engine_url="https://fusion.screamingface.ai");sfc.login();pp(sfc.authenticated)
# %%
pp(mmlu_lb:=sf.leaderboards.get((mmlu:='inspect-mmlu')))
pp(gsm8k_lb:=sf.leaderboards.get((gsm8k:='inspect-gsm8k')))
# %%
class Cfg(SimpleNamespace):__repr__=lambda _:super().__repr__()  # type:ignore
pp(cfg:=Cfg(models=Cfg(
    strong='openai/gpt-4.1-mini',
    weak='mistralai/ministral-14b-2512',
    synth='inclusionai/ling-3.0-tiny'
  ), seed=42,limit=5,threaded=False,#Cfg(cases=[(7.0, 7.5), (7.5, 8), (8,8.5),(8.5,9)],)
  benches=(gsm8k, ),
))
for k, v in cfg.models.__dict__.items(): setattr(cfg.models, k, f'openrouter/{v}')
# %%
from decimal import Decimal; import json; import os; import requests;or_models=requests.get("https://openrouter.ai/api/v1/models",
(params:={"output_modalities": "all", "sort": "pricing-low-to-high", "min_price": "0.000000", "endpoints": "/api/v1/chat/completions",})).json()['data']
summary = [{"id": m["id"], "name": m["name"],
  "in": Decimal(m.get("pricing", {}).get("prompt", "0")), "out": Decimal(m.get("pricing", {}).get("completion", "0")),
  "ctx": m.get("context_length"),"modalities":m["architecture"].get("output_modalities", [])}for m in or_models]
intok, outtok, m1 = 128_000, 128_000, 1_000_000
summary.sort(key=lambda x: x["in"]*intok + x["out"]*outtok)
fst = [s for s in summary if s['id'].endswith(':free')]
from rich.table import Table; t = Table("id", "i/1m", "o/1m", "ctx", "$")
for sums in (summary[len(fst):len(fst)+10], summary[-10:]):
  t.add_section()
  for m in sums:
    ec = m["in"]*intok + m["out"]*outtok
    t.add_row(m["id"], f"{m['in']*m1:.2g}", f"{m['out']*m1:.2g}", f"{m['ctx']:,}", f"{ec:.2f}")
pp(t)
# %%
import hashlib;import itertools as it;import json;import os;from decimal import Decimal; from datetime import datetime, timezone; from pathlib import Path; from typing import NamedTuple
import numpy as np; import pandas as pd; import requests; import screamingface as sf; from IPython.display import display; from tqdm.auto import tqdm
pp(f"""{(fusion:=sf.Fusion([
  sf.Model(cfg.models.strong, name='strong-baseline'),
  sf.Model(cfg.models.weak, name='weak-baseline')],
  synthesizer=cfg.models.synth))}""")
(CACHE_DIR:=Path("data")/"cache/routellm-baseline").mkdir(parents=True, exist_ok=True)
(RESULTS_DIR:=Path("data")/"results/routellm-baseline").mkdir(parents=True, exist_ok=True)
# %%
all_futs = []
from concurrent.futures import ThreadPoolExecutor as Exec
class Log:
  def __init__(s):s.data=[]
  def __call__(s,e:sf.Event):s.data.append(e)
  def __repr__(s):return f'<Log(n={len(s.data)},last={str(s.data[-1] if s.data else None)[:40]})>'
class TkMock:
  def __init__(s,*a,**kw): pp(f'[tkmock]ignore:{a=}{kw=}')
  def submit(s,f,*a,**kw): pp(f'[tkmock]call:{f}({a=},{kw=})');return f(*a,**kw)
  def shutdown(s,*a,**kw): pp(f'[tkmock]ignore:{a=}{kw=}')
  def __repr__(s): return f'<TkMock>'
k=lambda x:int(x * 1_000);r=lambda x,y:list(range(k(x), k(y)))

kws=[{'cases':r(*c)} for c in cfg.threaded.cases] if cfg.threaded else [{'limit':cfg.limit}]
executor=Exec(max_workers=len(kws)) if cfg.threaded else TkMock()
pp(f"{executor=}")
for kw in kws:
  for bid in cfg.benches:
    f = executor.submit(sfc.evaluate,
        (recipes := (fusion, )),
        benchmark=bid, progress=False, on_event=(log:=Log()), answer_seed=cfg.seed, capture=True, **kw)
    all_futs.append((f, {"log":log,'kw':kw}))
print(f"{len(all_futs)=}")
executor.shutdown(wait=False)
# %%
for f,i in all_futs: pp(f)
for f,i in all_futs: pp(i['log'])
# %%
def logfmt(log:sf.events.Log|sf.events.Terminated|sf.events.Usage):
  repr = [log.sequence,log.timestamp.__format__('%y-%m-%d-%H:%M')]
  match type(log):
    case sf.events.Log:repr+=[log.body]
    case sf.events.Terminated:repr+=[log.status]
    case sf.events.Usage:repr+=[log.usage]
  return tuple(repr)

pp(logfmt(log.data[-1]))
# %%
for l in log.data[-3:]:pp(logfmt(l))
# %%
all_reports = []
if (fs := [(f,i['log']) for f, i in all_futs if f]):
  pp([type(f) for f, _ in fs])
  pp([l for f, l in fs])
  for f, l in fs:
    if isinstance(f, sf.report.Report):
      all_reports.append(f)
pp(f'{all_reports=}')
# %%
if (REPORT:=False):
  assert len(all_reports) == 1, f'check! {all_reports=}'
  assert len(cands:=all_reports[0].candidates)==1, f'check!{cands=}'
  score = sf.leaderboards.submit(
      cands[0], authors=["tkukurin@gmail.com"],
      authors_metadata={"tkukurin@gmail.com": {"full_name": "Toni Kukurin"}},
      paper_metadata={
        "title": "GestaltFace RouteLLM Replication",
        "url": "https://github.com/tkukurin/gestaltface",
        "citation": "Toni Kukurin",
      },
  )
  pp(f"{score.id=}, {score.verified_by_screamingface=}")
else: pp(f'warn: not submitting report')
